# -*- coding: utf-8 -*-
"""
input_policy_ad.py

An advanced, LLM-guided input policy for Android ad detection within the DroidBot framework.
This version is redesigned to FOCUS ON TRIGGERING ADS, not just identifying them.
"""

from collections import deque
import os
import re
import json
import time
import logging
import random
from typing import List, Dict, Any, Optional, Set, Tuple

# Third-party libraries
try:
    from openai import AzureOpenAI, APIError
    from PIL import Image
except ImportError:
    print("Please install required packages: pip install openai pillow")
    exit(1)

# DroidBot core components
from droidbot.input_policy import UtgBasedInputPolicy, StopExplorationException
from droidbot.input_event import InputEvent, TouchEvent, KeyEvent, RestartAppEvent, ScrollEvent, SetTextEvent, KillAppEvent
from droidbot.input_policy3 import Utils
from droidbot.utils_for_llm_policy import ContextManager, StaticKnowledgePrompt, LLMHelper
from droidbot.device_state import DeviceState
from droidbot.experience_manager import ExperienceManager

MAX_EXPLORATION_STEPS = 20000
MAX_STEPS_OUTSIDE = 1
VLM_IMAGE_MIN_SIZE_RATIO = 0.08
AD_SUCCESS_ACTIVITIES = {
    "com.huawei.browser",
    "com.android.vending", "com.google.android.gms.ads.AdActivity",
    "com.facebook.ads.AudienceNetworkActivity", "com.applovin.adview.AppLovinFullscreenActivity",
    "com.unity3d.services.ads.adunit.AdUnitActivity", "com.mopub.mobileads.MoPubFullscreenActivity",
    "com.ironsource.sdk.controller.ControllerActivity", "com.android.chrome",
    "com.sec.android.app.sbrowser", "com.android.browser", "org.mozilla.firefox", "com.opera.browser", "com.huawei.android.internal.app"
}
AD_KEYWORDS = {
    # English Keywords
    "ad", "ads", "advert", "banner", "sponsor", "promotion", "install", 
    "download", "free", "offer", "deal", "discount", "sale", "open", "play",
    "update", "win", "cash", "bonus", "prize", "exclusive", "special",

    # Chinese Keywords
    "广告", "推广", "推荐", "返利", "红包", "赚钱", "福利", "优惠", 
    "免费", "零元", "秒杀", "特价", "专享", "赢取", "现金", "奖励",
    "打开", "下载", "安装", "查看", "领取", "立即", "点击", "详情", 
    "购买", "仅需", "元", "折"
}

class AdScoringService:
    def __init__(self, stage1_data: Dict):
        self.logger = logging.getLogger(self.__class__.__name__); self.stage1_data = stage1_data
        self.ad_related_activities = set(stage1_data.get("ad_related_activities", []))
        self.ad_components = set(c.get("name") for c in stage1_data.get("ad_components", []))

    def score_view(self, view: Dict, current_activity: str, vlm_result: Optional[str]) -> Tuple[float, List[str]]:
        """
        Calculates an ad score with upgraded logic for keywords and layouts.
        """
        # 获取 view 属性
        class_name = (view.get('class') or '').lower()
        text = view.get('text') or ''
        content_desc = view.get('content_description') or ''
        resource_id = (view.get('resource_id') or '').lower()
        
        score, reasons = 0.0, []
        
        # a. keyword 识别
        text_content = (text + " " + content_desc).lower()
        found_keywords = {keyword for keyword in AD_KEYWORDS if keyword in text_content}
        if found_keywords:
            score += 0.8 + min(len(found_keywords) * 0.1, 0.2) 
            reasons.append(f"Contains ad keywords: {', '.join(list(found_keywords)[:3])}")
        # b. vlm 识别没有 text description 的 image view
        if vlm_result:
            if "[AD]" in vlm_result:
                score += 0.9
                reasons.append(f"VLM classified as AD")
            elif "[POTENTIAL_AD]" in vlm_result:
                score += 0.4
                reasons.append(f"VLM classified as POTENTIAL_AD")
        # c. static information, class name & resource id
        if 'adview' in class_name or ('ad' in class_name and 'layout' not in class_name):
            score += 0.6
            reasons.append(f"Suspicious class name: {view.get('class')}")
        if any(comp_name and comp_name in class_name for comp_name in self.ad_components):
            score += 0.7
            reasons.append("Matches Stage 1 ad component")
        if 'ad' in resource_id or 'banner' in resource_id:
            score += 0.5
            reasons.append(f"Suspicious resource ID: {view.get('resource_id')}")
        # d. layout keyword
        if 'layout' in class_name and found_keywords:
            score += 0.3
            reasons.append("Layout contains ad text, likely an ad container.")
        # e. activity context
        if current_activity in self.ad_related_activities:
            score += 0.1
            reasons.append("In a known ad-related activity")
        # score clip
        return min(score, 1.0), reasons

class LLMAdHunterPolicy(UtgBasedInputPolicy):
    def __init__(self, device, app, random_input, **kwargs):
        super(LLMAdHunterPolicy, self).__init__(device, app, random_input)

        # ! vlm debug
        self.cv_mode = kwargs.get("cv_mode")

        self.logger = logging.getLogger(self.__class__.__name__)
        self.logger.info("Initializing LLM-Guided Ad TRIGGERING Policy (v.Ultimate)...")
        self.api_key = kwargs.get("api_key")
        self.azure_endpoint = kwargs.get("azure_endpoint")

        # TODO: stage 1 dir path; include summary.json & utg.js
        offline_utg_path = kwargs.get("stage1_utg_js_path")
        stage1_path = kwargs.get("stage1_result_path")

        self.ablation_mode = kwargs.get("ablation_mode", "all")
        if self.ablation_mode == "no_static":
            stage1_path = "None"
        elif self.ablation_mode == "no_context":
            offline_utg_path = "None"
        elif self.ablation_mode == "none":
            offline_utg_path = "None"
            stage1_path = "None"

        # if self.cv_mode:
        #     offline_utg_path = "None"
        #     stage1_path = "None"

        self.context_manager = ContextManager(offline_utg_path=offline_utg_path, summary_json_path=stage1_path)
        self.static_prompt = StaticKnowledgePrompt(summary_json_path=stage1_path)
        
        if not all([self.api_key, self.azure_endpoint, stage1_path]): 
            raise ValueError("Missing required arguments")
        self.stage1_data = self._load_stage1_results(stage1_path)

        # gpt4o mini
        self.llm_helper = LLMHelper(self.api_key, self.azure_endpoint, self.device.output_dir)

        self.ad_scorer = AdScoringService(self.stage1_data)
        self.current_step = 0
        self.exploration_report = self._initialize_report()
        self.event_trace = []
        self._num_steps_outside = 0
        self._num_restarts = 0

        self.ad_trigger_tracker: Set[str] = set()
        self.successful_cv_triggers: Dict[str, List[List[int]]] = {}

        self.logger.info(f"ablation mode: {self.ablation_mode}")

        # experience summary: json 文件
        experience_db_path = kwargs.get("experience_db_path")
        self.logger.info(f"Loading experience database from: {experience_db_path}")
        self.experience_manager = ExperienceManager(experience_db_path, self.api_key)

    def _get_stable_state_identifier(self, state: DeviceState) -> str:
        try:
            # 1. 打开截图
            screenshot_path = state.screenshot_path
            if not os.path.exists(screenshot_path):
                return f"cv_fallback_{state.foreground_activity}" # 备用方案
            img = Image.open(screenshot_path)
            # 2. 缩小并灰度化 (p-hash 的核心步骤)
            # 缩小到 32x32，可以有效忽略细节差异，关注整体布局
            img_hash = img.resize((32, 32), Image.LANCZOS).convert('L')
            # 3. 将图像像素数据转为字符串并哈希
            return f"phash_{hash(img_hash.tobytes())}"
        except Exception as e:
            self.logger.error(f"Failed to generate perceptual hash for state: {e}")
            return f"cv_fallback_{state.foreground_activity}" # 异常时的备用方案
        # --- 标准模式: 结构指纹 ---
        

    def _generate_experience_summary(self, trigger_path: List[Dict]) -> Optional[str]:
        """
        Uses an LLM with separate system and user prompts to summarize a successful trigger path into a concise heuristic.
        """
        if not trigger_path:
            return None

        # 1. System Prompt: 定义角色、任务和输出要求。这部分是静态的，不会随输入改变。
        system_prompt = (
            "You are an expert Android app tester specializing in identifying ad-triggering patterns. "
            "Your task is to analyze a sequence of user actions that successfully triggered an advertisement and summarize it into a single, concise, and generalizable heuristic. "
            "This heuristic will serve as a guideline for testing other similar applications."
            "\n"
            "Guidelines for the summary:\n"
            "1. **Be Concise:** Aim for a single, impactful sentence.\n"
            "2. **Be Generalizable:** Focus on the *semantic meaning* of the UI elements (e.g., 'daily rewards', 'bonus feature'), not their exact text or resource IDs.\n"
            "3. **Be Actionable:** The summary should be a clear strategy that another agent can follow.\n"
            "\n"
            "High-Quality Examples:\n"
            "- 'Clicking on daily check-in or reward buttons often leads to a video ad offer.'\n"
            "- 'In gaming apps, look for 'Watch to Earn' or 'Get Bonus' options on the results screen.'\n"
            "- 'Exploring premium or pro feature sections in utility apps is a good way to encounter ads.'"
        )

        # 2. User Prompt: 提供本次任务的具体输入数据。
        path_description = []
        for i, event_dict in enumerate(trigger_path):
            view_info = event_dict.get('view', {}) or {}
            text = view_info.get('text') or view_info.get('content_description') or "N/A"
            action_verb = "Touched" if event_dict.get('event_type') == 'touch' else "Interacted with"
            component_class = (view_info.get('class', 'component')).split('.')[-1]
            
            # 优化了路径描述，使其包含更多上下文信息
            path_description.append(f"Step {i+1}: {action_verb} a '{component_class}' with text/desc: '{text[:40]}'.")

        user_prompt = "".join(path_description)
        self.logger.info(f"User Prompt for Experience Summary:\n{user_prompt}")

        # 3. 调用支持system/user分离的LLM接口
        try:
            response = self.llm_helper.query_llm_system_user(system_prompt, user_prompt)
            if response:
                cleaned_response = response.strip().strip('"').strip("'")
                
                if cleaned_response == "NO_HEURISTIC_FOUND":
                    self.logger.info("LLM determined no strong heuristic was found in the path. Skipping summary.")
                    return None  # 明确返回 None
                self.logger.info(f"LLM generated a new heuristic: '{cleaned_response}'")
                return cleaned_response
            return None
            
        except Exception as e:
            self.logger.error(f"Failed to generate experience summary with system/user prompt: {e}")
            return None

    def _UtgBasedInputPolicy__update_utg(self):
        """
        rewrite the original UTG update function to integrate ContextManager updates.
        """
        # super().__update_utg()
        if self.last_event is None or isinstance(self.last_event, KillAppEvent):
            return
        if self.current_state.is_popup:    # change the state_str of popup window. TODO check whether it works correctly
            if self.last_state is not None and self.last_state.parent_state is not None:
                # last state is also a popup
                self.current_state.parent_state = self.last_state.parent_state
            else:
                self.current_state.parent_state = self.last_state
        self.utg.add_transition(self.last_event, self.last_state, self.current_state)

        self.logger.info("Attempting to update ContextManager with the latest transition...")

        # 2. 检查是否是有效的状态转换，如果是，则更新我们的上下文管理器
        if self.last_event is None or isinstance(self.last_event, KillAppEvent) or self.last_state is None:
            return
        try:
            ad_triggered = False
            current_activity_name = self.current_state.foreground_activity
            if any(current_activity_name.startswith(pkg) for pkg in AD_SUCCESS_ACTIVITIES):
                ad_triggered = True
            self.context_manager.update_after_transition(
                self.last_state,
                self.current_state,
                self.last_event,
                ad_triggered=ad_triggered
            )
            self.logger.info("ContextManager updated with the latest transition.")
        except Exception as e:
            self.logger.error(f"Failed to update ContextManager: {e}", exc_info=True)

    def _load_stage1_results(self, path: str) -> Dict:
        self.logger.info(f"Loading Stage 1 results from: {path}")
        try:
            with open(path, 'r', encoding='utf-8') as f: data = json.load(f)
            self.logger.info(f"Successfully loaded Stage 1 data for {data.get('app_info', {}).get('package_name')}")
            return data
        except (IOError, json.JSONDecodeError) as e:
            return {}
            self.logger.error(f"Fatal: Could not load Stage 1 results from {path}. Error: {e}")
            raise RuntimeError("Stage 1 results are essential for this policy.") from e

    def _initialize_report(self) -> Dict:
        return {"app_info": self.stage1_data.get("app_info"), "test_start_time": time.strftime("%Y-%m-%d %H:%M:%S"), "successful_ad_triggers": []}

    def _save_report(self):
        report_path = os.path.join(self.device.output_dir, "stage2_ad_trigger_report.json")
        try:
            with open(report_path, 'w', encoding='utf-8') as f: json.dump(self.exploration_report, f, indent=2)
        except IOError as e: self.logger.error(f"Failed to save exploration report: {e}")

    def _find_text_in_children(self, parent_view: Dict, all_views: List[Dict], actionable_view_strs: Set[str]) -> str:
        # * 父组件可以交互，但是没有 text 信息，从孩子获取
        texts = []
        if 'children' not in parent_view:
            return ""
        # children index list 
        queue = deque(parent_view['children'])
        while queue:
            child_index = queue.popleft()
            if not (0 <= child_index < len(all_views)):
                continue
            child_view = all_views[child_index]
            # 跳过可交互的子组件
            if child_view.get('view_str') in actionable_view_strs:
                continue
            child_text = child_view.get('text') or child_view.get('content_description')
            if child_text:
                texts.append(child_text.strip())
            if 'children' in child_view:
                queue.extend(child_view.get('children', []))
        return " ".join(texts)

    def _get_actionable_views_from_state(self, state: DeviceState) -> List[Dict]:
        # TODO: Add bound information
        all_views = state.views
        if not all_views: return []
        # 获取全部可交互的组件
        actionable_views_pre_scan = [v for v in all_views if (v.get('clickable') or v.get('long_clickable') or v.get('editable') or v.get('scrollable') or v.get('checkable'))]
        actionable_view_strs = {v.get('view_str') for v in actionable_views_pre_scan}
        # 确保每个组件都有描述文本
        final_actionable_views = []
        for view in actionable_views_pre_scan:
            if not view.get('visible', True):
                continue
            view_text = view.get('text') or view.get('content_description')
            if not view_text:   # 通过借用 un-actionable children 的 text 来补全
                inherited_text = self._find_text_in_children(view, all_views, actionable_view_strs)
                if inherited_text:
                    view['inherited_text'] = inherited_text
                else:
                    # 如果是ImageView类组件且没有描述，调用VLM生成描述
                    class_name = view.get('class', '').lower()
                    is_image_like = 'imageview' in class_name or 'surfaceview' in class_name or 'banner' in class_name
                    if is_image_like and self.ablation_mode != "no_vlm_view":
                        vlm_description = self._get_vlm_analysis_if_needed(state, view)
                        view['vlm_description'] = vlm_description
            
            final_actionable_views.append(view)

        deduplicated_views = [] # 利用 view 的 signature 来去重
        seen_signatures = set()
        for view in final_actionable_views:
            display_text = view.get('text') or view.get('content_description') or view.get('inherited_text') or view.get('vlm_description') or ""
            formatted_text = self._get_formatted_view_text(display_text)
            signature = (
                view.get('class'),
                formatted_text,
                view.get('resource_id')
            )
            if signature not in seen_signatures:
                seen_signatures.add(signature)
                view_str = view.get('view_str')
                if view_str not in self.ad_trigger_tracker:
                    deduplicated_views.append(view)
                else:
                    self.logger.info(f"Skipping ad trigger view: {view_str} (already triggered)")
        self.logger.info(f"Deduplicated actionable views: from {len(final_actionable_views)} down to {len(deduplicated_views)}.")
        return deduplicated_views

    def _get_element_screenshot(self, state: DeviceState, view: Dict) -> Optional[str]:
        try:
            full_screenshot_path = state.screenshot_path
            if not os.path.exists(full_screenshot_path): return None
            full_img = Image.open(full_screenshot_path)
            bounds = view.get('bounds')
            if not bounds or len(bounds) != 2: return None
            left, top, right, bottom = bounds[0][0], bounds[0][1], bounds[1][0], bounds[1][1]
            img_width, img_height = full_img.size
            left, top, right, bottom = max(0, left), max(0, top), min(img_width, right), min(img_height, bottom)
            if right <= left or bottom <= top: return None
            element_img = full_img.crop((left, top, right, bottom))
            element_dir = os.path.join(self.device.output_dir, "element_screenshots")
            os.makedirs(element_dir, exist_ok=True)
            view_str = view.get('view_str', '')
            view_str_hash = abs(hash(view_str)) if view_str else abs(hash(str(view)))
            timestamp = int(time.time() * 1000)  # 添加时间戳确保唯一性
            element_path = os.path.join(element_dir, f"element_{timestamp}_{view_str_hash}.png")
        
            
            element_img.save(element_path)
            return element_path
        except Exception as e:
            self.logger.error(f"Failed to crop element screenshot: {e}")
            return None

    def _get_formatted_view_text(self, text: str, max_len: int = 80, context_window: int = 30) -> str:
        # * 过长 text 阶段，保留 keyword 附近的文字，或者保留前后部分
        if not text or len(text) <= max_len:
            return text if text else "N/A"
        # 有 keyword
        lower_text = text.lower()
        for keyword in AD_KEYWORDS:
            keyword_pos = lower_text.find(keyword)
            if keyword_pos != -1:
                start = max(0, keyword_pos - context_window)
                end = min(len(text), keyword_pos + len(keyword) + context_window)
                snippet = text[start:end] # add '...'
                return f"... {snippet.strip()} ..."
        # 没有 keyword，简单截断
        half_len = max_len // 2 - 3
        return f"{text[:half_len]}...{text[-half_len:]}"

    def _is_view_in_bounds_list(self, view_bounds: List[List[int]], blacklisted_bounds_list: List[List[int]]) -> bool:
        """
        检查一个 CV 视图的中心点是否落在任何一个被拉黑的边界框内。
        Args:
            view_bounds: 当前视图的边界框, 格式为 [[x1, y1], [x2, y2]]
            blacklisted_bounds_list: 当前状态下所有被拉黑的边界框列表, 格式为 [[x1, y1, x2, y2], ...]
        Returns: 如果视图被拉黑则为 True, 否则为 False
        """
        if not view_bounds or not blacklisted_bounds_list:
            return False
        # 计算当前视图的中心点
        vx1, vy1 = view_bounds[0]
        vx2, vy2 = view_bounds[1]
        center_x = (vx1 + vx2) / 2
        center_y = (vy1 + vy2) / 2
        # 检查中心点是否落在任何一个黑名单区域内
        for bl_bounds in blacklisted_bounds_list:
            bl_x1, bl_y1, bl_x2, bl_y2 = bl_bounds
            if bl_x1 <= center_x <= bl_x2 and bl_y1 <= center_y <= bl_y2:
                self.logger.info(f"CV view at center ({center_x:.0f}, {center_y:.0f}) is blacklisted by bounds {bl_bounds}.")
                return True
        return False

    def generate_event_based_on_utg(self) -> Optional[InputEvent]:
        start_time = time.time()
        # 1. 预算检查
        if self.current_step >= MAX_EXPLORATION_STEPS:
            self.logger.info("Exploration budget reached. Stopping.")
            raise StopExplorationException()

        current_state = self.current_state
        if not current_state:
            self.logger.error("Could not get current device state.")
            return None

        # 2. 优先检查当前前景是否为成功状态(Google play or browser))
        current_activity_name = current_state.foreground_activity
        self.logger.info(f"current acitivity name: {current_activity_name}")
        if any(current_activity_name.startswith(pkg) for pkg in AD_SUCCESS_ACTIVITIES):
            self.logger.info(f"✅ SUCCESS! Ad triggered. Landed on activity: {current_activity_name}")
            # 这里的 event_trace 就是 trigger_path
            trigger_path_dicts = [e.to_dict() for e in self.event_trace]
            trigger_info = {"trigger_step": self.current_step, "final_activity": current_activity_name, "trigger_path": trigger_path_dicts}
            self.exploration_report["successful_ad_triggers"].append(trigger_info)
            
            # ^ 生成经验总结
            self.exploration_report["successful_ad_triggers"].append(trigger_info)
            self.logger.info("Generating experience summary for this successful path...")
            summary = self._generate_experience_summary(trigger_path_dicts)
            if summary and self.last_state:
                self.experience_manager.add_experience(self.last_state, summary)

            self.logger.info(f"Successful last event information: {self.last_event}")
            if self.last_event and hasattr(self.last_event, 'view') and self.last_event.view:
                triggered_view_str = self.last_event.view.get('view_str')
                if triggered_view_str:
                    self.logger.info(f"Recording successful ad trigger for view: {triggered_view_str}")
                    self.ad_trigger_tracker.add(triggered_view_str)

            elif self.cv_mode and self.last_state and isinstance(self.last_event, TouchEvent):
                stable_id = self._get_stable_state_identifier(self.last_state)
                self.logger.info(f"Recording successful CV trigger for state: {stable_id}")
                
                clicked_x, clicked_y = self.last_event.x, self.last_event.y
                for view in self.last_state.views:
                    bounds = view.get('bounds')
                    if bounds and bounds[0][0] <= clicked_x <= bounds[1][0] and bounds[0][1] <= clicked_y <= bounds[1][1]:
                        success_bounds = [bounds[0][0], bounds[0][1], bounds[1][0], bounds[1][1]]
                        # 在当前 state 的列表中初始化或添加
                        if stable_id not in self.successful_cv_triggers:
                            self.successful_cv_triggers[stable_id] = []
                        # 为避免重复添加，做一个简单的检查
                        is_duplicate = any(
                            abs(b[0] - success_bounds[0]) < 5 and abs(b[1] - success_bounds[1]) < 5
                            for b in self.successful_cv_triggers[stable_id]
                        )
                        if not is_duplicate:
                            self.successful_cv_triggers[stable_id].append(success_bounds)
                            self.logger.info(f"Added bounds {success_bounds} to successful triggers for state {stable_id}.")
                        break
            
            self._save_report()
            self.logger.info("Resetting app to search for new ad triggers.")
            self.event_trace = []
            self._num_steps_outside = 0
            self._num_restarts = 0
            return RestartAppEvent(app=self.app)

        # 3. 如果不是成功状态，再检查我们 App 自身的状态
        activity_depth = current_state.get_app_activity_depth(self.app)
        self.logger.info(f"Current activity depth for {self.app.package_name}: {activity_depth}")
        
        # APP 在活动栈中，但不是成功状态 --> 尝试恢复
        if activity_depth < 0:
            self.logger.warning("App is not in activity stack and not in a success state. Trying to recover.")
            self.event_trace = []
            if self._num_restarts < 1:
                self._num_restarts += 1
                return KeyEvent(name="BACK")
            else:
                self._num_restarts = 0
                return RestartAppEvent(app=self.app)

        # App 在后台，尝试恢复
        elif activity_depth > 0:
            self._num_restarts = 0
            self._num_steps_outside += 1
            self.logger.warning(f"App is in background for {self._num_steps_outside} steps.")
            if self._num_steps_outside > MAX_STEPS_OUTSIDE:
                self.logger.error("App has been in background for too long, restarting.")
                self.event_trace = []
                self._num_steps_outside = 0
                return RestartAppEvent(app=self.app)
            else:
                return KeyEvent(name="BACK")

        # APP 在前台
        self._num_steps_outside = 0
        self._num_restarts = 0
        self.current_step += 1
        self.logger.info(f"--- Step {self.current_step}/{MAX_EXPLORATION_STEPS} ---")

        # ? old version cv_mode ==================== VLM mode ====================
        # ! new version: LLM as the only one entry
        # if self.cv_mode:
        #     self.logger.info("🔧 DEBUG MODE: Using coordinate-based event generation")
        #     return self._generate_event_based_on_vlm(current_state)
        # ! ==============================================================
        # ! version 1: collect view, ad-score, select top10 views, llm final decision
        # event = self._plan_next_trigger_event(current_state)
        # ! version 2: use context manager & static summary.json to generate prompt
        event = self._generate_event_based_on_llm(current_state)
        end_time = time.time()
        self.logger.info(f"Event planning took {end_time - start_time:.2f} seconds.")
        if event:
            self.event_trace.append(event)
            self._log_and_record_step(current_state, event)
            return event
        else:
            self.logger.warning("Could not plan an event. Trying to go back to escape.")
            return KeyEvent(name="BACK")
    
    def _generate_event_based_on_llm(self, state: DeviceState) -> Optional[InputEvent]:
        """
        Generate full prompt with three contexts (view text, static information, utg & history context) and let LLM decide the best action.
        """
        self.logger.info(f"Planning next event for state: {state.state_str[-8:]}")

        # * Part 1: Extract actionable views, text descriptions
        # ^ Part 1-1: unity-apps, use vlm to generate description
        if self.cv_mode:
            self.logger.info("CV Mode enabled: Using VLM to generate view descriptions.")
            cv_output_path = state.cv_output_path
            self.logger.info(f"========VLM cv_output_path: {cv_output_path} ============")
            cv_views = state.views
            if not cv_views or not cv_output_path or not os.path.exists(cv_output_path):
                self.logger.warning("CV views or annotated screenshot not found. Cannot proceed.")
                return self._fallback_to_first_component(cv_views if cv_views else [], state)
        
            # use VLM to get view description
            vlm_result_str = self.llm_helper.query_vlm_for_view_descriptions(cv_output_path)
            self.logger.info(f"vlm_result_str: {vlm_result_str}")
            if vlm_result_str:
                try:    # 转化为需要的格式
                    actionable_views = []
                    if vlm_result_str.startswith('```json'):
                        vlm_result_str = vlm_result_str[len('```json'):].strip().rstrip('```').strip()
                    descriptions = json.loads(vlm_result_str)
                    vlm_views_map = {item['id']: item['description'] for item in descriptions}
                    stable_id = self._get_stable_state_identifier(state)
                    cv_successful_triggers_list = self.successful_cv_triggers.get(stable_id , [])
                    for i, view in enumerate(cv_views):
                        if i == 0: 
                            continue
                        desc = vlm_views_map.get(i, "N/A")
                        bounds = view.get('bounds')
                        if self._is_view_in_bounds_list(bounds, cv_successful_triggers_list):
                            self.logger.info(f"Skipping already successful CV ad trigger on this state.")
                            continue
                        if bounds:  #"l_t_r_b"
                            bounds_str = "_".join(map(str, [bounds[0][0], bounds[0][1], bounds[1][0], bounds[1][1]]))
                            unique_view_id = f"{state.state_str}_{bounds_str}"
                        else:
                            unique_view_id = f"{state.state_str}_unknownbounds_{i}"
                        if self.ablation_mode == "no_vlm_view":
                            actionable_views.append({
                                'view_str': unique_view_id, # state_str+bound 作为id
                                'text': f"View with bound {view.get('bounds')}.", # VLM 生成的描述就是這裡的 "text"
                                'bounds': view.get('bounds'),
                                'clickable': True 
                            })
                        else:
                            actionable_views.append({
                                'view_str': unique_view_id, # state_str+bound 作为id
                                'text': desc, # VLM 生成的描述就是這裡的 "text"
                                'bounds': view.get('bounds'),
                                'clickable': True 
                            })
                except (json.JSONDecodeError, KeyError) as e:
                    self.logger.error(f"Failed to parse VLM descriptions: {e}")
                    actionable_views = []
            else:
                self.logger.info("Standard Mode: Using view tree (Accessibility service) to get actionable views.")
        else:
            actionable_views = self._get_actionable_views_from_state(state)
        if not actionable_views:
            self.logger.warning("No actionable views on the current screen.")
            if self.cv_mode:
                return self._fallback_to_first_component(state.views if state.views else [], state)
            return KeyEvent(name="BACK")
        
        self.logger.info(f"Found {len(actionable_views)} actionable views on the current screen.")

        if self.cv_mode:
            micro_context_str = "### 1. Current Screen Options (Actionable Elements)\n"
            for i, view in enumerate(actionable_views):
                full_vlm_description = view.get('text', '')
                micro_context_str += (
                    f"- View {i}: Text='{full_vlm_description}'\n"
                )
            back_option_index = len(actionable_views)
            micro_context_str += f"- View {back_option_index}: Type='BackButton', Text='[BACK] Return to previous screen', Res-ID='system_back_button'\n"
        
            micro_context_str += (  # hint for vlm-views
                "\n**Action Hint:** Prioritize any view with the `[AD HINT]` tag. "
                "If multiple are tagged, choose the most direct ad trigger (e.g., a button over a banner).\n"
            )
        else:
            micro_context_str = "### 1. Current Screen Options (Actionable Elements)\n"
            for i, view in enumerate(actionable_views):
                # keyword & text clip
                view_text = view.get('text') or view.get('content_description') or view.get('inherited_text')
                formatted_text = self._get_formatted_view_text(view_text)
                if view.get('vlm_description'):
                    formatted_text = view.get('vlm_description')
                # view_text = self._get_formatted_view_text(view_text)
                micro_context_str += (f"- View {i}: Type='{view.get('class', 'N/A').split('.')[-1]}', "f"Text='{formatted_text}', Res-ID='{view.get('resource_id', 'N/A')}'\n")
            back_option_index = len(actionable_views)
            micro_context_str += f"- View {back_option_index}: Type='BackButton', Text='[BACK] Return to previous screen', Res-ID='system_back_button'\n"
        
            self.logger.info(f"{micro_context_str}")

        if self.ablation_mode == "no_static" or self.ablation_mode == "none":
            static_knowledge_str = ''
        else:
            # * Part 2: Offline static knowledge
            # 需要将 DroidBot state 对象转为 StaticKnowledgePrompt 需要的 dict
            state_dict_for_static = {
                # ! '/'处理
                "current_activity": state.foreground_activity.replace("/", ""),
                "state_hash": state.state_str,
                "visible_components": state.views
            }
            static_knowledge_str = self.static_prompt._generate_knowledge_base_string(state_dict_for_static)

        if self.ablation_mode == "no_context" or self.ablation_mode == "none":
            context_dict = {}
        else:
            # * Part 3: UTG and history context
            context_dict = self.context_manager.build_prompt(state.state_str)

        if self.ablation_mode == "no_experience" or self.ablation_mode == "none":
            relevant_experiences = []
        else:
            # * Part 4: RAG
            relevant_experiences = self.experience_manager.get_relevant_experiences(state)
        experience_str = ""
        if relevant_experiences:
            experience_str += "### 4. Past Experiences from Similar Apps (Heuristics to Consider)\n"
            for i, exp in enumerate(relevant_experiences):
                experience_str += f"- {exp}\n"

        self.logger.info(f"Relevant experiences found: {experience_str}")

        # prompt concat
        user_prompt = f"{micro_context_str}---\n" + \
        f"### 2. Strategic Context (Your Map and Memory)\n" + \
        f"{context_dict}" + \
        f"---\n" + \
        f"### 3. Static App Knowledge (Offline Analysis)\n" + \
        f"{static_knowledge_str}\n" + \
        f"---\n" + \
        f"{experience_str}"

        example_json = {
            "reasoning": "<briefly explain your choice based on the heuristics, e.g., 'Choosing element 4, as the text 'Install' is a high-confidence ad trigger.'>",
            "ad_possibility_score": "<float, your 0.0-1.0 score for the current screen>",
            "choice": "<integer, the index of your chosen element>"
        }
        # system prompt
        system_prompt = "You are an AI agent designed to strategically navigate an Android app to find and trigger advertisements.\nYour goal is to analyze the provided context and select the single best UI element to interact with on the current screen.\n" + \
        "Decision-Making Heuristics:\nPriority 1: Identify High-Confidence Ad Triggers. High-confidence signals include:\n" + \
        "- Text with strong ad-related intent (in any language), such as install prompts ('Install', 'Free', '安装', '免费'), reward/bonus offers ('Reward', 'Bonus', '奖励'), offer viewing ('View Offer', '了解详情').\n" + \
        "- Business listing or promotion patterns: entity names, locations, addresses, contact info, opening hours, price or booking prompts (e.g., hotel, restaurant, yacht charter info).\n" + \
        "If any such element exists, select the most prominent or clickable one (prefer first in visual order if multiple candidates).\n" + \
        "By Static Knowledge: If no such text is found, check if any element's Res-ID matches a known ad container (e.g., 'adView').\n" + \
        "Priority 2: Strategic Exploration. If no high-confidence triggers are found, use the Strategic Context to explore. Prioritize elements that lead to promising, unvisited states (visited: 0) or those with a high Potential AD Score. Use the Recent History to avoid unproductive loops.\n" + \
        "Priority 3: Strategic Navigation. Use the [BACK] option when:\n" + \
        "- You're in a screen that has no ad-related elements and doesn't seem promising (like settings pages)\n" + \
        "- You recognize that going back would lead to a more promising path based on the context\n" + \
        "Screen Analysis Task:\nYou must also provide an ad_possibility_score from 0.0 to 1.0 for the current screen. This score is your confidence that the screen itself is an ad or is filled with ad-related content. For example, a standard app settings page might be 0.1, while a screen with multiple app install prompts (like the one in the current input) should be 0.8 or higher.\n" + \
        "Input Context:\nCurrent Screen Options: A numbered list of actionable UI elements.\nStrategic Context: Your map (Annotated Local Map) and memory (Recent History).\nStatic App Knowledge: Offline analysis and expert hints about the app. \n" + \
        "Output Format:\nYour response MUST be a single, valid JSON object with NO additional text.\n" + \
        "Example Output:\n" + json.dumps(example_json, indent=2)
        
        # final_prompt = f"{system_prompt}\n\n{user_prompt}"
        # self.logger.info(f"System prompt: {system_prompt}")
        # self.logger.info(f"User prompt: {user_prompt}")

        
        # --- 调用LLM并解析 ---
        llm_response = self.llm_helper.query_llm_system_user(system_prompt, user_prompt)
        # self.logger.info(f"LLM response: {llm_response}")

        self.logger.info(type(llm_response))

        llm_response_dict = json.loads(llm_response) if isinstance(llm_response, str) else llm_response
        self.logger.info(type(llm_response_dict))
        llm_choice_index = llm_response_dict.get("choice") if isinstance(llm_response_dict, dict) else None

    
        # 模拟响应
        # llm_response = {"reasoning": "Choosing element 0 to explore the main part of the app.", "choice": 0, "ad_possibility_score": 0.7}
        llm_score = llm_response_dict.get("ad_possibility_score")
        if llm_score is not None:
            # new_state 是我们刚到达的、LLM刚刚评分的页面
            self.context_manager.utg_manager.update_llm_ad_score(
                state_id=state.state_str,
                llm_observation_score=llm_score
            )

        if llm_choice_index is not None and llm_choice_index == len(actionable_views):
            self.logger.info(f"LLM chose to go BACK. Reasoning: {llm_response_dict.get('reasoning')}")
            return KeyEvent(name="BACK")

        if llm_choice_index is not None and 0 <= llm_choice_index < len(actionable_views):
            target_view = actionable_views[llm_choice_index]
            self.logger.info(f"LLM chose element #{llm_choice_index}. Reasoning: {llm_response_dict.get('reasoning')}")

            if self.cv_mode:
                bounds = target_view.get('bounds')
                if bounds:
                    x1, y1 = bounds[0]
                    x2, y2 = bounds[1]
                    target_x = (x1 + x2) / 2
                    target_y = (y1 + y2) / 2
                    return TouchEvent(x=target_x, y=target_y)
            else:
                action_type, input_text = self._get_action_details_for_view(target_view)
                if action_type:
                    action = Utils.pack_action(
                        app=self.app, 
                        action_type=action_type,
                        target_element=target_view,
                        input_text=input_text
                    )
                    return action
                return None # 伪代码
        
        self.logger.warning("LLM decision was invalid or failed. No action taken.")
        return None

    def _generate_event_based_on_vlm(self, current_state: DeviceState) -> Optional[InputEvent]:
        """
        坐标调试模式：通过CV模式获取视图，并让VLM决定点击哪个组件
        """
        self.logger.info(f"🔧 DEBUG Step {self.current_step}/{MAX_EXPLORATION_STEPS} - Using VLM to identify clickable components")

        # 1. 获取CV模式检测到的视图信息和可视化结果
        cv_output_path = current_state.cv_output_path
        views = current_state.views
        
        if not views or not cv_output_path or not os.path.exists(cv_output_path):
            self.logger.warning("Failed to get CV views or output path")
            # 回退到固定坐标点击
            xy = [0.75, 0.05, 0.95, 0.18]
            x = (xy[0] + xy[2]) / 2 * current_state.width
            y = (xy[1] + xy[3]) / 2 * current_state.height
            self.logger.info(f"🔧 Fallback: Clicking at coordinates ({x}, {y})")
            return TouchEvent(x=x, y=y)
        
        # 2. 构建VLM提示以选择组件
        self.logger.info(f"Found {len(views)-1} components via CV mode")
        # VLM分析图片中的组件
        vlm_result = self.llm_helper.query_vlm_screenshot(cv_output_path)
        
        if not vlm_result:
            self.logger.warning("VLM analysis failed")
            # 如果有组件，默认选择第一个非根组件
            if len(views) > 1:
                view = views[1]  # 跳过根视图(index 0)
                x1, y1 = view['bounds'][0]
                x2, y2 = view['bounds'][1]
                target_x = (x1 + x2) / 2
                target_y = (y1 + y2) / 2
                self.logger.info(f"🔧 Fallback: Clicking first CV component at ({target_x}, {target_y})")
                return TouchEvent(x=target_x, y=target_y)
            else:
                # 没有组件时使用预定义坐标
                xy = [0.75, 0.05, 0.95, 0.18]
                x = (xy[0] + xy[2]) / 2 * current_state.width
                y = (xy[1] + xy[3]) / 2 * current_state.height
                self.logger.info(f"🔧 Fallback: No components found, clicking at ({x}, {y})")
                return TouchEvent(x=x, y=y)
        
        # 3. 直接处理VLM返回的数组格式 [3,1,5]
        try:
            import json
            component_indices = json.loads(vlm_result)
            self.logger.info(f"VLM result parsed as array: {component_indices}")
            
            # 确保结果是一个列表且不为空
            if isinstance(component_indices, list) and component_indices:
                target_index = component_indices[0]
                
                if 1 <= target_index < len(views):  # 验证索引有效性
                    view = views[target_index]
                    x1, y1 = view['bounds'][0]
                    x2, y2 = view['bounds'][1]
                    target_x = (x1 + x2) / 2
                    target_y = (y1 + y2) / 2
                    
                    self.logger.info(f"🔧 VLM suggested clicking component #{target_index} at ({target_x}, {target_y})")
                    self.logger.info(f"VLM array result: {vlm_result}")
                    
                    # 边界检查
                    target_x = max(10, min(target_x, current_state.width - 10))
                    target_y = max(10, min(target_y, current_state.height - 10))
                    
                    # 创建触摸事件
                    return TouchEvent(x=target_x, y=target_y)
        except (json.JSONDecodeError, TypeError, ValueError) as e:
            self.logger.error(f"Error parsing VLM result as array: {e}")
            # 回退到原有的解析方式
            try:
                # 提取数字索引，这里使用正则表达式匹配"#数字"模式
                matches = re.findall(r'#(\d+)', vlm_result)
                component_indices = [int(match) for match in matches if match.isdigit()]
                
                if component_indices:
                    # 使用VLM识别的第一个组件索引
                    target_index = component_indices[0]
                    
                    if 1 <= target_index < len(views):  # 验证索引有效性
                        view = views[target_index]
                        x1, y1 = view['bounds'][0]
                        x2, y2 = view['bounds'][1]
                        target_x = (x1 + x2) / 2
                        target_y = (y1 + y2) / 2
                        
                        self.logger.info(f"🔧 VLM suggested clicking component #{target_index} (regex) at ({target_x}, {target_y})")
                        
                        # 边界检查
                        target_x = max(10, min(target_x, current_state.width - 10))
                        target_y = max(10, min(target_y, current_state.height - 10))
                        
                        # 创建触摸事件
                        return TouchEvent(x=target_x, y=target_y)
            except Exception as e:
                self.logger.error(f"Error parsing VLM result with regex: {e}")
        
        # 4. 所有解析方法都失败，回退到第一个组件
        return self._fallback_to_first_component(views, current_state)

    def _fallback_to_first_component(self, views, current_state):
        """封装回退逻辑，使代码更简洁"""
        # 如果有组件，默认选择第一个非根组件
        if len(views) > 1:
            view = views[1]  # 第一个非根组件
            x1, y1 = view['bounds'][0]
            x2, y2 = view['bounds'][1]
            target_x = (x1 + x2) / 2
            target_y = (y1 + y2) / 2
            self.logger.info(f"🔧 Fallback: Clicking first CV component at ({target_x}, {target_y})")
            return TouchEvent(x=target_x, y=target_y)
        
        # 最终回退：固定坐标点击
        xy = [0.75, 0.05, 0.95, 0.18]
        x = (xy[0] + xy[2]) / 2 * current_state.width
        y = (xy[1] + xy[3]) / 2 * current_state.height
        self.logger.info(f"🔧 Ultimate fallback: Clicking at coordinates ({x}, {y})")
        return TouchEvent(x=x, y=y)

    def _get_action_details_for_view(self, view: Dict) -> Tuple[Optional[str], Optional[str]]:
        """
        Determines the best action type and necessary text for a given view.
        Returns a tuple of (action_type, input_text).
        """
        # 优先级：clickable > scrollable > editable
        self.logger.info(f"Determining action for view: {view}")
        if view.get('clickable'):
            return 'touch', None
        if view.get('long_clickable'):
            return 'long_touch', None
        if view.get('scrollable'):
            return 'scroll DOWN', None
        if view.get('editable'):
            return 'set_text', 'Hello World'
        if view.get('checkable'):  # 新增
            return 'touch', None
        return None, None
            
    def _plan_next_trigger_event(self, state: DeviceState) -> Optional[InputEvent]:
        self.logger.info(f"Planning next ad trigger event based on current state.: {state}")
        actionable_views = self._get_actionable_views_from_state(state)
        if not actionable_views:
            self.logger.info("No actionable views on the current screen.")
            return None
        scored_views = []
        for view in actionable_views:
            vlm_result = self._get_vlm_analysis_if_needed(state, view)
            score, reasons = self.ad_scorer.score_view(view, state.foreground_activity, vlm_result)
            scored_views.append({"view": view, "score": score, "reasons": reasons})
        scored_views.sort(key=lambda x: x['score'], reverse=True)

        for i, item in enumerate(scored_views[:10]):
            view = item['view']
            simple_class = (view.get('class') or "N/A").split('.')[-1]
            
            # 格式化输出
            log_str = (
                f"#{i+1}: Score={item['score']:.2f} | "
                f"Class='{simple_class}', "
                f"Res-ID='{view.get('resource_id', 'N/A')}', "
                f"Text='{view.get('text') or view.get('content_description', '')}'"
            )
            self.logger.info(log_str)
        self.logger.info("-----------------------------------------------------------------")

        llm_choice_index = self._get_llm_trigger_decision(state, scored_views)
        
        target_view = None
        if llm_choice_index is not None and 0 <= llm_choice_index < len(scored_views):
            chosen_view_data = scored_views[llm_choice_index]
            self.logger.info(f"LLM chose to act on element with trigger potential score {chosen_view_data['score']:.2f}")
            target_view = chosen_view_data['view']
        else:
            self.logger.warning("LLM decision failed or invalid. Fallback: acting on highest potential element.")
            if scored_views:
                target_view = scored_views[0]['view']
        
        if target_view:
            # 1. 先決定動作類型和所需文字
            action_type, input_text = self._get_action_details_for_view(target_view)

            if not action_type:
                self.logger.warning(f"Chosen view is not actionable: {target_view.get('view_str')}")
                return None

            # 2. 用完整的參數呼叫 pack_action
            self.logger.info(f"Packing action of type '{action_type}' for the chosen view.")
            action = Utils.pack_action(
                app=self.app, 
                action_type=action_type,
                target_element=target_view,
                input_text=input_text
            )
            return action
        
        return None

    def _get_llm_trigger_decision(self, state: DeviceState, scored_views: List[Dict]) -> Optional[int]:
        top_n = 5; element_summary = []
        for i, item in enumerate(scored_views[:top_n]):
            view_text = item['view'].get('text') or item['view'].get('content_description')
            summary = (f" - Element {i}: Type='{item['view'].get('class', 'N/A').split('.')[-1]}', Text='{view_text[:30] if view_text else 'N/A'}', TriggerPotentialScore={item['score']:.2f}")
            element_summary.append(summary)
        prompt = (
            "You are an agent trying to TRIGGER advertisements in an app. Your goal is to perform an action (like a click or scroll) that leads to a full-screen ad, a video ad, or opens an app store page.\n\n"
            f"CONTEXT:\n - App: {self.app.package_name}\n - Current Activity: {state.foreground_activity}\n\n"
            "Based on the following UI elements and their 'Trigger Potential' scores, which one should you act on to achieve your goal?\n"
            f"{chr(10).join(element_summary)}\n\n"
            "TASK: Respond with ONLY the integer index of the best element to act on to TRIGGER an ad (e.g., '0')."
        )
        response = self.llm_helper.query_llm(prompt)
        if response:
            match = re.search(r'\d+', response)
            if match:
                try: return int(match.group(0))
                except ValueError: return None
        return None
        
    def _get_vlm_analysis_if_needed(self, state: DeviceState, view: Dict) -> Optional[str]:
        class_name = view.get('class', '').lower(); has_text = view.get('text') or view.get('content_description'); is_image_like = 'imageview' in class_name or 'surfaceview' in class_name or 'banner' in class_name
        if is_image_like and not has_text:
            bounds = view.get('bounds', [[0,0],[0,0]]); width = bounds[1][0] - bounds[0][0]; height = bounds[1][1] - bounds[0][1]
            if state.width and state.height:
                if (width * height) / (state.width * state.height) > VLM_IMAGE_MIN_SIZE_RATIO:
                    element_screenshot_path = self._get_element_screenshot(state, view)
                    if element_screenshot_path: 
                        vlm_description = self.llm_helper.query_vlm(element_screenshot_path)
                        self.logger.info(f"VLM description for ImageView {element_screenshot_path}: {vlm_description}")
                        return vlm_description
        return None
        
    def _log_and_record_step(self, state: DeviceState, event: InputEvent):
        self.logger.info(f"Action Taken: {event.get_event_str(state)}")

