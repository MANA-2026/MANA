import os
import json
import re
import glob
from collections import defaultdict
from pathlib import Path
import shutil
class Stage1Postprocessor:
    def __init__(self, utg_result_dir, ad_clues_file, output_file=None):
        self.utg_result_dir = utg_result_dir
        self.ad_clues_file = ad_clues_file
        self.output_file = output_file
        
        self.apk_hash = os.path.basename(utg_result_dir)
        
        self.results = {
            "apk_hash": self.apk_hash,
            "app_info": {},
            "ad_libraries": [],
            "ad_components": [],
            "ad_layouts": [],
            "state_ad_scores": {},
            "visited_states": [],
            "discovered_ads": [],
            "ad_network_traffic": [],
            "ad_related_activities": [],
            "potential_ad_triggers": []
        }
    
    def process(self):
        self._process_static_clues()
        self._process_utg_data()
        self._process_logcat()
        self._process_event_network_correlation()
        self._generate_report()
        print(f"Results saved to: {self.output_file}")
        return self.results
    
    def _process_static_clues(self):
        
        try:
            with open(self.ad_clues_file, 'r') as f:
                clues = json.load(f)
            
            self.results["app_info"] = clues.get("apk_info", {})
            
            manifest_clues = clues.get("manifest_clues", {})
            ad_components = []
            for component in manifest_clues.get("components", []):
                ad_components.append({
                    "type": "manifest_component",
                    "name": component
                })
            
            layout_clues = clues.get("layout_clues", {})
            ad_layouts = []
            
            for layout_file, views in layout_clues.items():
                layout_ad_views = []
                
                for view in views:
                    view_info = {
                        "view_class": view.get("view_class", ""),
                        "id_name": view.get("id_name", "N/A"),
                        "id_int_hex": view.get("id_int_hex", "N/A"),
                    }
                    layout_ad_views.append(view_info)
                    
                    ad_components.append({
                        "type": "layout_view",
                        "name": view.get("view_class", ""),
                        "layout": layout_file
                    })
                
                ad_type = self._infer_ad_type_from_layout(layout_file)
                
                ad_layouts.append({
                    "layout_file": layout_file,
                    "views": layout_ad_views,
                    "likely_ad_type": ad_type
                })
            
            code_clues = clues.get("code_clues", {})
            ad_libraries = set()
            ad_activities = set()

            for class_name, methods in code_clues.items():
                ad_library = self._extract_ad_library(class_name)
                if ad_library:
                    ad_libraries.add(ad_library)
                
                if "Activity" in class_name:
                    ad_activities.add(class_name)
                    
                    ad_triggers = []
                    for method_desc in methods:
                        try:
                            method_name = method_desc.split("Method '")[1].split("'")[0]
                            
                            trigger_importance = 1.0
                            if "show" in method_name.lower():
                                trigger_importance = 3.0
                            elif "load" in method_name.lower() or "init" in method_name.lower():
                                trigger_importance = 2.0
                            
                            ad_triggers.append({
                                "activity": class_name,
                                "method": method_name,
                                "description": method_desc,
                                "importance": trigger_importance
                            })
                        except Exception as e:
                            continue
                    
                    if ad_triggers:
                        self.results["potential_ad_triggers"].extend(ad_triggers)

            self.results["ad_libraries"] = list(ad_libraries)
            self.results["ad_components"] = ad_components
            self.results["ad_layouts"] = ad_layouts
            self.results["ad_related_activities"] = list(ad_activities)
            
        except Exception as e:
            print(f"Error: {e}")
    
    def _process_utg_data(self):
        
        try:
            states_dir = os.path.join(self.utg_result_dir, "states")
            visited_states = []
            state_ad_scores = {}
            
            for state_file in glob.glob(os.path.join(states_dir, "*.json")):
                with open(state_file, 'r') as f:
                    state_data = json.load(f)
                
                state_id = state_data.get("state_str", "")
                
                if not state_id:
                    continue
                visited_states.append(state_id)
                
                ad_score = 0.0
                ad_views = []
                
                foreground_activity = state_data.get("foreground_activity", "")
                if foreground_activity in self.results["ad_related_activities"]:
                    ad_score += 0.3
                
                views = state_data.get("views", [])
                
                for view in views:
                    view_ad_score, view_reasons = self._calculate_view_ad_score(view)
                    if view_ad_score > 0:
                        ad_score += view_ad_score
                        ad_views.append({
                            "view_str": view.get("view_str", ""),
                            "class": view.get("class", ""),
                            "resource_id": view.get("resource_id", ""),
                            "text": view.get("text", ""),
                            "ad_score": view_ad_score,
                            "reasons": view_reasons
                        })

                if ad_score > 0:
                    ad_score = min(ad_score, 1.0)
                    state_ad_scores[state_id] = ad_score
                    
                    if ad_score > 0.6:
                        self.results["discovered_ads"].append({
                            "state_id": state_id,
                            "activity": foreground_activity,
                            "ad_score": ad_score,
                            "ad_views": ad_views,
                            "screenshot": state_data.get("screenshot", "")
                        })
            
            self.results["visited_states"] = visited_states
            self.results["state_ad_scores"] = state_ad_scores
            
        except Exception as e:
            print(f"Error: {e}")
    
    def _process_logcat(self):
        
        logcat_file = os.path.join(self.utg_result_dir, "logcat.txt")
        if not os.path.exists(logcat_file):
            print(f"logcat doesn't exist: {logcat_file}")
            return
        
        try:
            ad_network_traffic = []
            ad_keywords = [
                r"\bad\b", r"\bads\b", r"advert", r"banner", r"interstitial", 
                r"rewarded", r"promotion", r"admob", r"doubleclick"
            ]
            exclusion_words = [
                "authentication", "bad", "load", "adapter", "shadow", 
                "thread", "gradle", "padding", "reading", "adding"
            ]
            strong_ad_indicators = [
                "AdView", "AdActivity", "AdRequest", "AdLoader", "AdManager",
                "showAd", "loadAd", "InterstitialAd", "NativeAd", "RewardedAd"
            ]
            ad_domains = [
                "doubleclick.net", "googleads", "adcolony.com", "applovin.com", 
                "mopub.com", "unity3d.ads", "admob", "facebook.com/ads"
            ]
            
            network_patterns = [
                r"https?://[^\s]+",
                r"NetworkRequest: ([^\s]+)"
            ]
            
            with open(logcat_file, 'r', errors='ignore') as f:
                for line in f:
                    lower_line = line.lower()
                    
                    matched_keywords = []
                    for indicator in strong_ad_indicators:
                        if indicator.lower() in lower_line:
                            matched_keywords.append(indicator)
                    
                    if not matched_keywords:
                        for kw in ad_keywords:
                            if re.search(kw, lower_line):
                                keyword_context = re.search(r'\w*' + kw.strip('\\b') + r'\w*', lower_line)
                                if keyword_context:
                                    matched_word = keyword_context.group(0)
                                    if not any(excl in matched_word for excl in exclusion_words):
                                        matched_keywords.append(matched_word)
                    
                    is_ad_related = len(matched_keywords) > 0
                    
                    if " Ads " in line and not is_ad_related:
                        matched_keywords.append("Ads log category")
                        is_ad_related = True
                    
                    for pattern in network_patterns:
                        matches = re.findall(pattern, line)
                        for match in matches:
                            url = match.strip()
                            matched_domains = []
                            for domain in ad_domains:
                                if domain in url.lower():
                                    matched_domains.append(domain)
                            
                            is_ad_domain = len(matched_domains) > 0
                            
                            if is_ad_domain or is_ad_related:
                                traffic_entry = {
                                    "url": url,
                                    "log_line": line.strip(),
                                    "is_ad_related": is_ad_domain or is_ad_related,
                                    "matched_domains": matched_domains,
                                    "matched_keywords": matched_keywords
                                }
                                ad_network_traffic.append(traffic_entry)
                                
                                if matched_domains:
                                    print(f"发现广告域名匹配: {', '.join(matched_domains)} in URL: {url[:60]}...")
                                if matched_keywords:
                                    print(f"发现广告关键词匹配: {', '.join(matched_keywords)} in log: {line[:60]}...")
            
            self.results["ad_network_traffic"] = ad_network_traffic
            
        except Exception as e:
            print(f"Error: {e}")

    def _process_event_network_correlation(self):
        events_dir = os.path.join(self.utg_result_dir, "events")
        if not os.path.exists(events_dir):
            return
        
        ad_network_traffic = self.results.get("ad_network_traffic", [])
        if not ad_network_traffic:
            return
        event_traffic_map = []
        all_events = []
        
        try:
            event_files = glob.glob(os.path.join(events_dir, "event_*.json"))
            if not event_files:
                return
            for event_file in event_files:
                try:
                    with open(event_file, 'r') as f:
                        event_data = json.load(f)
                        file_time = os.path.basename(event_file).replace('event_', '').replace('.json', '')
                        if not event_data.get("time"):
                            event_data["time"] = file_time
                        event_data["_filename"] = os.path.basename(event_file)
                        
                        all_events.append(event_data)
                except Exception as e:
                    print(f"Error occurs in {event_file}: {e}")
            
            all_events.sort(key=lambda x: x.get("time", ""))
            
            if all_events:
                sample_event = all_events[0]
                print(f"event time: {sample_event.get('time', 'N/A')} (file: {sample_event.get('_filename', 'N/A')})")
            
            if ad_network_traffic:
                sample_traffic = ad_network_traffic[0]
                sample_time = self._extract_time_from_logcat(sample_traffic.get("log_line", ""))
            
            traffic_timestamps = []
            for i, traffic in enumerate(ad_network_traffic):
                traffic_time = self._extract_time_from_logcat(traffic.get("log_line", ""))
                timestamp = self._parse_time(traffic_time) if traffic_time else None
                traffic_timestamps.append((timestamp, i))
            
            valid_traffic = [(ts, idx) for ts, idx in traffic_timestamps if ts is not None]
            
            time_window = 5
            
            for event in all_events:
                event_time = event.get("time", "")
                if not event_time:
                    continue
                
                event_timestamp = self._parse_time(event_time)
                
                if not event_timestamp:
                    continue
                
                related_traffic = []
                for ts, idx in valid_traffic:
                    time_diff = ts - event_timestamp
                    
                    if 0 <= time_diff <= time_window:
                        traffic = ad_network_traffic[idx]
                        related_traffic.append({
                            "traffic": traffic,
                            "time_diff": f"{time_diff:.2f}秒"
                        })
                
                if related_traffic:
                    event_info = event.get("event", {})
                    event_traffic_map.append({
                        "event": {
                            "type": event_info.get("event_type", ""),
                            "time": event_time,
                            "from_state": event.get("start_state", ""),
                            "to_state": event.get("stop_state", ""),
                            "event_str": event.get("event_str", "")
                        },
                        "related_traffic": related_traffic
                    })
            
            self.results["event_traffic_correlation"] = event_traffic_map
            
            if event_traffic_map:
                self._identify_ad_trigger_paths(event_traffic_map)
            
        except Exception as e:
            import traceback
            traceback.print_exc()
        
    def _identify_ad_trigger_paths(self, event_traffic_map):
        
        state_transition_counts = defaultdict(int)
        state_transition_details = defaultdict(list)
        
        for correlation in event_traffic_map:
            event = correlation.get("event", {})
            from_state = event.get("from_state", "")
            to_state = event.get("to_state", "")
            
            if from_state and to_state:
                transition_key = f"{from_state} -> {to_state}"
                state_transition_counts[transition_key] += 1
                
                state_transition_details[transition_key].append({
                    "event_type": event.get("type", ""),
                    "traffic_count": len(correlation.get("related_traffic", [])),
                    "time": event.get("time", "")
                })
        
        frequent_ad_triggers = []
        for transition, count in sorted(state_transition_counts.items(), key=lambda x: x[1], reverse=True):
            if count >= 2:
                states = transition.split(" -> ")
                frequent_ad_triggers.append({
                    "from_state": states[0],
                    "to_state": states[1],
                    "trigger_count": count,
                    "details": state_transition_details[transition]
                })
        
        self.results["frequent_ad_triggers"] = frequent_ad_triggers
        
        if frequent_ad_triggers:
            print("发现频繁触发广告的状态转换:")
            for trigger in frequent_ad_triggers[:5]:
                print(f"  {trigger['from_state']} -> {trigger['to_state']} (触发{trigger['trigger_count']}次)")

    def _parse_time(self, time_str):
        try:
            # 1. 处理ISO格式 (2025-06-25T15:25:48.617Z)
            if 'T' in time_str:
                from datetime import datetime
                dt = datetime.fromisoformat(time_str.replace('Z', '+00:00'))
                return dt.timestamp()
            
            # 2. 处理DroidBot文件名格式 (2025-06-25_154432)
            if '_' in time_str:
                from datetime import datetime
                parts = time_str.split('_')
                if len(parts) == 2:
                    date_part = parts[0]  # YYYY-MM-DD
                    time_part = parts[1]  # HHMMSS
                    
                    # 检查时间部分是否不包含冒号且长度为6 (HHMMSS)
                    if ':' not in time_part and len(time_part) == 6:
                        # 插入冒号: HHMMSS -> HH:MM:SS
                        formatted_time = f"{time_part[:2]}:{time_part[2:4]}:{time_part[4:]}"
                        dt = datetime.strptime(f"{date_part} {formatted_time}", "%Y-%m-%d %H:%M:%S")
                        return dt.timestamp()
                    elif ':' in time_part:
                        # 已有冒号的格式 (HH:MM:SS)
                        dt = datetime.strptime(f"{date_part} {time_part}", "%Y-%m-%d %H:%M:%S")
                        return dt.timestamp()
            
            # 3. 处理logcat时间格式: 06-25 15:25:48.617
            if '-' in time_str and ':' in time_str and len(time_str.split('-')[0]) == 2:
                from datetime import datetime
                import time
                current_year = time.localtime().tm_year
                try:
                    # 尝试带毫秒的格式
                    dt = datetime.strptime(f"{current_year}-{time_str}", "%Y-%m-%d %H:%M:%S.%f")
                    return dt.timestamp()
                except ValueError:
                    # 尝试不带毫秒的格式
                    dt = datetime.strptime(f"{current_year}-{time_str}", "%Y-%m-%d %H:%M:%S")
                    return dt.timestamp()
                    
        except Exception as e:
            print(f"时间解析错误 '{time_str}': {str(e)}")
        
        return None

    def _extract_time_from_logcat(self, log_line):
        """从logcat行提取时间"""
        try:
            # 格式通常为: 06-25 15:25:48.617 8573 8573 I Tag: Message
            if not log_line:
                return None
            parts = log_line.split(maxsplit=1)
            if len(parts) < 2:
                return None
            date_part = parts[0]
            time_parts = log_line.split(maxsplit=2)
            if len(time_parts) < 3:
                return None
            time_part = time_parts[1]
            return f"{date_part} {time_part}"
        except Exception:
            return None
    
    def _generate_report(self):
        """生成最终报告"""
        print("生成Stage 1总结报告...")
        
        # 如果未指定输出文件，使用默认名称
        if not self.output_file:
            self.output_file = f"{self.apk_hash}_stage1_summary.json"
        
        # 保存结果到文件
        with open(self.output_file, 'w') as f:
            json.dump(self.results, f, indent=2)
    
    def _infer_ad_type_from_layout(self, layout_file):
        """从布局文件名推断可能的广告类型"""
        layout_lower = layout_file.lower()
        
        if "banner" in layout_lower:
            size_indicators = ["small", "medium", "large", "very_small"]
            for indicator in size_indicators:
                if indicator in layout_lower:
                    return f"{indicator}_banner_ad"
            return "banner_ad"
        elif "interstitial" in layout_lower:
            return "interstitial_ad"
        elif "native" in layout_lower:
            if "banner" in layout_lower:
                return "native_banner_ad"
            return "native_ad"
        elif "rewarded" in layout_lower:
            return "rewarded_ad"
        elif "ad" in layout_lower:
            return "general_ad"
        else:
            return "unknown"
    
    def _extract_ad_library(self, class_name):
        """从类名中提取广告库名称"""
        ad_libs = {
            "com.google.android.gms.ads": "Google AdMob",
            "com.facebook.ads": "Facebook Audience Network",
            "com.mopub": "MoPub",
            "com.unity3d.ads": "Unity Ads",
            "com.applovin": "AppLovin",
            "com.amazon.device.ads": "Amazon Ads",
            "com.startapp.sdk": "StartApp",
            "com.inmobi.ads": "InMobi",
            "com.chartboost.sdk": "Chartboost",
            "com.adcolony": "AdColony"
        }
        
        for lib_package, lib_name in ad_libs.items():
            if lib_package in class_name:
                return lib_name
        
        # 如果没有匹配到已知广告库，但类名包含广告相关关键词
        if any(kw in class_name.lower() for kw in ["ad", "ads", "adview", "banner"]):
            parts = class_name.split('.')
            if len(parts) >= 3:
                return '.'.join(parts[:3])
        
        return None
    
    def _calculate_view_ad_score(self, view):
        """计算视图的广告分数"""
        score = 0.0
        reasons = []
        try:
            # 确保所有属性值都是字符串，即使原值为None
            # 检查类名
            class_name = str(view.get('class', '') or '').lower()
            ad_class_patterns = ['adview', 'bannerview', 'adactivity', 'interstitialad', 'nativeadview']
            if any(pattern in class_name for pattern in ad_class_patterns):
                score += 0.6
                reasons.append(f"Class name '{class_name}' matches ad pattern")
            
            # 检查资源ID - 改进的匹配策略
            resource_id = str(view.get('resource_id', '') or '').lower()
            
            # 1. 白名单模式 - 这些模式虽然包含'ad'但不是广告
            non_ad_patterns = [
                'header', 'shadow', 'load', 'thread', 'gradient', 'padding', 
                'fade', 'radio', 'dialog', 'upload', 'download', 'head', 
                'reading', 'adding', 'tradition', 'blade', 'trade', 'shade',
                'refresh'
            ]
            
            # 2. 精确匹配的广告ID模式
            exact_ad_patterns = [
                'ad', 'ads', 'adview', 'banner', 'promotion', 'sponsored',
                'adcontainer', 'adframe', 'adbanner', 'adlabel', 'admarker',
                'adplaceholder', 'adsview', 'interstitial'
            ]
            
            # 检查资源ID是否包含明确的广告标识
            is_likely_ad_id = False
            
            # 3. 直接匹配已知的广告ID模式
            for pattern in exact_ad_patterns:
                # 匹配整词、ID开头或结尾
                if resource_id == pattern or resource_id.endswith(f"_{pattern}") or resource_id.startswith(f"{pattern}_"):
                    is_likely_ad_id = True
                    reasons.append(f"Resource ID contains strong ad indicator '{pattern}'")
                    score += 0.5
                    break
            
            # 如果未匹配到强指示器，但包含'ad'，进行更严格的检查
            if not is_likely_ad_id and ('ad' in resource_id or 'ads' in resource_id):
                # 检查是否在白名单中
                if any(non_ad in resource_id for non_ad in non_ad_patterns):
                    # 这是一个误报，不增加分数
                    pass
                else:
                    # 使用正则表达式查找独立的'ad'词
                    import re
                    if re.search(r'(^|_)ad(_|$)|(^|_)ads(_|$)', resource_id):
                        score += 0.4
                        reasons.append(f"Resource ID '{resource_id}' suggests ad")
            
            # 4. 特殊处理: 明确的广告移除按钮
            if 'remove_ads' in resource_id or 'removead' in resource_id:
                score += 0.6
                reasons.append(f"Resource ID '{resource_id}' is a remove-ads button")
            
            # 检查文本内容
            text = str(view.get('text', '') or '').lower()
            content_desc = str(view.get('content_description', '') or '').lower()
            combined_text = f"{text} {content_desc}"
            
            # 改进广告关键词匹配
            strong_ad_keywords = ['advertisement', 'sponsored', 'promotion', 'remove ads']
            if any(keyword in combined_text for keyword in strong_ad_keywords):
                score += 0.4
                matched = next(keyword for keyword in strong_ad_keywords if keyword in combined_text)
                reasons.append(f"Text contains strong ad keyword '{matched}'")
            else:
                # 弱关键词需要更谨慎的匹配
                import re
                weak_ad_keywords = ['ad', 'ads']
                for keyword in weak_ad_keywords:
                    if re.search(r'\b' + keyword + r'\b', combined_text):
                        score += 0.3
                        reasons.append(f"Text contains ad keyword '{keyword}'")
                        break
                
                # 其他可能的广告相关词，但分数较低
                other_keywords = ['install', 'free', 'offer']
                # 特殊处理: 避免单独的'download'被误判
                if 'download' in combined_text and len(combined_text.split()) > 1:
                    score += 0.2
                    reasons.append(f"Text contains possible ad-related term 'download'")
                elif any(keyword in combined_text for keyword in other_keywords):
                    score += 0.2
                    matched = next(keyword for keyword in other_keywords if keyword in combined_text)
                    reasons.append(f"Text contains possible ad-related term '{matched}'")
            
            # 新增：与静态分析的布局信息匹配
            # 1. 精确类名匹配
            for component in self.results.get("ad_components", []):
                if component.get("type") == "layout_view":
                    component_class = component.get("name", "")
                    # 检查是否是精确匹配
                    if component_class == view.get('class', ''):
                        score += 0.8  # 大幅提高分数
                        layout_file = component.get("layout", "unknown")
                        reasons.append(f"Exact match with ad component from '{layout_file}'")
                        
                        # 进一步提高分数 - 如果是已知广告库的视图类
                        for lib in self.results.get("ad_libraries", []):
                            if lib.lower() in component_class.lower():
                                score += 0.4
                                reasons.append(f"Component from known ad library: {lib}")
                                break
                        break
                    
                    # 2. 部分类名匹配（处理内部类等情况）
                    elif component_class and component_class in str(view.get('class', '') or ''):
                        score += 0.5
                        layout_file = component.get("layout", "unknown")
                        reasons.append(f"Partial match with ad component from '{layout_file}'")
                        break
            
            # 检查是否为大尺寸图像 (可能是广告横幅)
            if 'image' in class_name:
                bounds = view.get('bounds', [[0, 0], [0, 0]])
                width = bounds[1][0] - bounds[0][0]
                height = bounds[1][1] - bounds[0][1]
                screen_ratio = (width * height) / (1080 * 1920)  # 假设标准屏幕
                
                if screen_ratio > 0.15 and not text and not content_desc:
                    score += 0.3
                    reasons.append("Large image without text (possible ad banner)")
        except Exception as e:
            print(f"计算视图广告分数时出错: {e}")
        
        return score, reasons


def main():
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    utg_base_dir = PROJECT_ROOT / "res/dynamic"
    clues_base_dir = PROJECT_ROOT / "res/static"
    output_dir = PROJECT_ROOT / "res/offline_results/stage1_summaries"
    output_dir_utg = PROJECT_ROOT / "res/offline_results/utg_results"
    os.makedirs(output_dir, exist_ok=True)
    
    apk_hashes = []
    for item in os.listdir(utg_base_dir):
        if os.path.isdir(os.path.join(utg_base_dir, item)):
            apk_hashes.append(item)
    
    processed_count = 0
    
    for apk_hash in apk_hashes:
        utg_dir = os.path.join(utg_base_dir, apk_hash)
        # 复制utg.js文件到目标目录
        utg_js_source = os.path.join(utg_dir, "utg.js")
        utg_js_target = os.path.join(output_dir_utg, f"{apk_hash}_utg.js")
        if os.path.exists(utg_js_source):
            shutil.copy2(utg_js_source, utg_js_target)
        
        clues_file = os.path.join(clues_base_dir, f"{apk_hash}.apk_ad_clues.json")
        if not os.path.exists(clues_file):
            print(f"警告: 未找到{apk_hash}的广告线索文件，跳过")
            continue
        output_file = os.path.join(output_dir, f"{apk_hash}_stage1_summary.json")
        
        try:
            processor = Stage1Postprocessor(utg_dir, clues_file, output_file)
            results = processor.process()
            
            processed_count += 1
        except Exception as e:
            print(f"处理{apk_hash}时出错: {e}")
            import traceback
            traceback.print_exc()
    


if __name__ == "__main__":
    main()