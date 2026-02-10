import json
import logging
from typing import List, Dict, Any, Optional, Set, Tuple

from collections import deque, defaultdict
import time

import networkx as nx
import os


def _load_json(file_path: str) -> Dict[str, Any]:
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"File not found error: The file {file_path} was not found.")
        return {}
    except json.JSONDecodeError:
        print(f"JSON decode error: The file {file_path} is not a valid JSON file.")
        return {}

# region static knowledge prompt
class StaticKnowledgePrompt:
    """
    一个根据静态分析报告生成LLM Prompt的策略类。
    该类在初始化时加载并预处理知识库，以便在运行时高效地为LLM生成上下文。
    """

    def __init__(self, summary_json_path: str):
        self.logger = logging.getLogger(self.__class__.__name__)
        self.logger.info(f"Initializing StaticKnowledgePrompt with summary file: {summary_json_path}")
        self.summary_data = _load_json(summary_json_path)
        if not self.summary_data:
            self.logger.warning(f"Failed to load or parse {summary_json_path}")

        self.logger.info("Pre-processing knowledge base for faster lookups...")
        # --- 进行预处理 ---
        
        self.ad_related_activities: Set[str] = set(self.summary_data.get("ad_related_activities", []))
        
        self.ad_component_classes: Set[str] = {
            comp['name'] for comp in self.summary_data.get("ad_components", []) 
            if comp.get('type') == 'layout_view'
        }
        
        self.ad_component_ids: Set[str] = set()
        package_name = self.summary_data.get("app_info", {}).get("package_name")
        if package_name:
            for layout in self.summary_data.get("ad_layouts", []):
                for view in layout.get("views", []):
                    id_name = view.get("id_name")
                    if id_name and id_name != "N/A":
                        self.ad_component_ids.add(f"{package_name}:id/{id_name}")
        
        self.triggers_by_activity: Dict[str, List] = self._create_dict_from_list("potential_ad_triggers", "activity")
        self.ads_by_activity: Dict[str, List] = self._create_dict_from_list("discovered_ads", "activity")
        
        self.logger.info("Pre-processing complete. Policy is ready.")


    def _create_dict_from_list(self, key: str, group_by_key: str) -> Dict[str, List]:
        """将JSON中的列表根据指定键分组为字典，用于加速查询。"""
        grouped_dict = {}
        for item in self.summary_data.get(key, []):
            group_value = item.get(group_by_key)
            if group_value:
                if group_value not in grouped_dict:
                    grouped_dict[group_value] = []
                grouped_dict[group_value].append(item)
        return grouped_dict

    def _generate_knowledge_base_string(self, current_state: Dict[str, Any]) -> str:
        """生成知识库部分的prompt"""
        unique_knowledge = set()
        current_activity = current_state.get("current_activity")

        # --- 层次一：直接命中 (Activity Level) ---
        if current_activity:
            self.logger.info(f"Analyzing current activity: {current_activity}")
            self.logger.info(f"ad_related_activities: {self.ad_related_activities}")
            if current_activity in self.ad_related_activities:
                msg = f"[Activity Match] Current activity '{current_activity.split('.')[-1]}' is listed as ad-related."
                self.logger.debug(msg)
                unique_knowledge.add(msg)
            if current_activity in self.triggers_by_activity:
                methods = [t.get('method') for t in self.triggers_by_activity[current_activity]]
                msg = f"[Activity Match] This activity contains potential ad trigger(s) in method(s): {methods}."
                self.logger.debug(msg)
                unique_knowledge.add(msg)
            if current_activity in self.ads_by_activity:
                score = self.ads_by_activity[current_activity][0].get('ad_score', 'N/A')
                msg = f"[Activity Match] Ads were previously found on this activity (score: {score})."
                self.logger.debug(msg)
                unique_knowledge.add(msg)

        # --- 层次二：组件关联 (Component Level) ---
        for component in current_state.get("visible_components", []):
            comp_class = component.get("class", "")
            comp_id = component.get("resource_id", "")
            if comp_class in self.ad_component_classes:
                msg = f"[Component Match] A visible component of class '{comp_class.split('.')[-1]}' is a known ad view type."
                self.logger.debug(msg)
                unique_knowledge.add(msg)
            if comp_id in self.ad_component_ids:
                msg = f"[Component Match] A visible component with resource_id '{comp_id}' is a known ad container."
                self.logger.debug(msg)
                unique_knowledge.add(msg)
        
        # --- 层次三：全局背景 (General Context) ---
        if self.summary_data.get("ad_libraries"):
            msg = f"[General Info] App uses ad libraries: {self.summary_data['ad_libraries']}."
            self.logger.debug(f"Adding general info: {msg}")
            unique_knowledge.add(msg)
        

        potential_insights = []
        for correlation in self.summary_data.get("event_traffic_correlation", []):
            ad_domains = set()
            event = correlation.get("event", {})
            if not event.get("from_state") == current_state.get("state_hash", ""):
                continue
            for traffic in correlation.get("related_traffic", []):
                ad_domains.update(traffic['traffic'].get('matched_domains', []))
            if ad_domains:
                potential_insights.append({
                        "event": event,
                        "domains": sorted(list(ad_domains))
                    })

                # potential_insights.append()

        # 2. 定义排序逻辑函数，根据您的优先级返回一个排序值 (值越小，优先级越高)
        def get_event_priority(insight):
            event_type = insight["event"].get("type", "")
            if event_type == "touch":
                return 1
            else:
                return 2

        # 3. 对收集到的情报根据优先级进行排序
        potential_insights.sort(key=get_event_priority)
        
        # 4. 只选择排序后的前3条，格式化后加入到最终的知识集合中
        for insight in potential_insights[:3]:
            event_str = insight["event"].get("event_str", "unknown event")
            domains = insight["domains"]
            msg = (f"[Actionable Insight]"
                   f"'{event_str}' was followed by ad traffic to domains like {domains}.")
            self.logger.debug(f"Adding prioritized insight to knowledge base: {msg}")
            unique_knowledge.add(msg)

        # --- 格式化输出 ---
        header = ""
        if not unique_knowledge:
            return header + "No specific static analysis knowledge found for the current state."
        
        knowledge_points = sorted(list(unique_knowledge))
        return header + "\n".join(f"* {point}" for point in knowledge_points)



# region history
class HistoryBuffer:
    def __init__(self, max_steps=5):
        self.max_steps = max_steps
        self.entries = deque()  # 每项为 (from_state_str, event_str, to_state_str, ad_triggered, timestamp)

    def add(self, from_state_str, event_str, to_state_str, ad_triggered=False):
        self.entries.append((from_state_str, event_str, to_state_str, bool(ad_triggered), time.time()))
        while len(self.entries) > self.adjusted_max():
            self.entries.popleft()

    def get_recent(self):
        return list(self.entries)

    def clear(self):
        self.entries.clear()

    def adjusted_max(self):
        # 自适应策略：如果最近多步都在同一 activity，则适当增加窗口
        if len(self.entries) < 2:
            return self.max_steps
        # 统计最近 N 条（初始窗口）去重 activity 数
        recent = list(self.entries)[-self.max_steps:]
        unique_states = len(set([e[0] for e in recent] + [e[2] for e in recent]))
        if unique_states <= 2:
            return int(self.max_steps * 1.5)  # 比如扩到 1.5 倍
        return self.max_steps
    
# endregion

# region UTG
class UTGManager:
    """
    记录 prompt 需要用到的 utg 相关信息，包括图关系、visited counter, depth, ad_score 等。
    """
    def __init__(self, offline_utg_path: str = None, summary_json_path: str = None):
        self.G: nx.DiGraph = nx.DiGraph()   # 维护 offline-online information
        self.first_state_id: str = ""
        self.logger = logging.getLogger(self.__class__.__name__)
        
        if summary_json_path:
            summary_data = _load_json(summary_json_path)
            initial_scores = summary_data.get("state_ad_scores", {})
            self.logger.info(f"Loaded {len(initial_scores)} initial state scores from summary.json.")

        if offline_utg_path:
            self._load_offline_utg(offline_utg_path, initial_scores)

        self.logger.info("UTGManager initialized. Total nodes in managed graph: %d", len(self.G.nodes()))

    def _load_utg_json(self, file_path: str) -> dict:
        try:    # load utg from utg.js explored from offline droidbot
            with open(file_path, 'r', encoding='utf-8') as f:
                js_content = f.read()
                start = js_content.find('{')
                end = js_content.rfind('}') + 1
                if start == -1 or end == 0:
                    raise json.JSONDecodeError("Could not find JSON object in JS file.", js_content, 0)
                return json.loads(js_content[start:end])
        except Exception as e:
            self.logger.error(f"Failed to load or parse offline UTG from {file_path}: {e}")
            return {}

    def _load_offline_utg(self, file_path: str,  initial_scores: Dict[str, float] = None):
        offline_utg_data = self._load_utg_json(file_path)
        if not offline_utg_data: return

        # 1. 添加所有离线节点，并将我们的元数据作为节点属性直接附加
        for node_data in offline_utg_data.get('nodes', []):
            state_id = node_data['state_str']
            initial_score = initial_scores.get(state_id, 0.1)
            self.G.add_node(
                state_id,
                **node_data,
                base_ad_score=initial_score,
                visit_count=0,
                status='offline_known'
            )
            # ? change to 'Launcher'
            if "<FIRST>" in node_data.get("label", ""):
                self.first_state_id = state_id
        for edge_data in offline_utg_data.get('edges', []):
            self.G.add_edge(edge_data['from'], edge_data['to'], **edge_data)

        # calculate depths for all nodes
        self._recalculate_all_depths()
        self.logger.info("Loaded and processed offline UTG.")

    def _recalculate_all_depths(self):
        if not self.G.nodes():
            return
        # 识别入口 node: {"label": "Launcher\n<FIRST>"}
        entry_point_name = None
        for node_id, node_data in self.G.nodes(data=True):
            label = node_data.get("label", "")
            if "<FIRST>" in label:
                entry_point_name = label.split('\n')[0].strip()
                self.logger.info(f"Discovered entry point name from <FIRST> node: '{entry_point_name}'")
                break
        if not entry_point_name:
            self.logger.error("Could not determine the entry point name because no <FIRST> node was found. Depth calculation aborted.")
            return
        
        root_node_ids = set()
        for node_id, node_data in self.G.nodes(data=True):
            if entry_point_name in node_data.get("label", ""):
                root_node_ids.add(node_id)

        for state_id in self.G.nodes():
            self.G.nodes[state_id]['depth'] = float('inf')

        # Multi-source BFS to calculate depths
        queue = deque()
        for root_id in root_node_ids:
            self.G.nodes[root_id]['depth'] = 0
            queue.append((root_id, 0))

        visited: Set[str] = root_node_ids.copy()

        while queue:
            current_id, current_depth = queue.popleft()

            for neighbor_id in self.G.successors(current_id):
                if neighbor_id not in visited:
                    visited.add(neighbor_id)
                    self.G.nodes[neighbor_id]['depth'] = current_depth + 1
                    queue.append((neighbor_id, current_depth + 1))
        
        for state_id in self.G.nodes():
            if self.G.nodes[state_id]['depth'] == float('inf'):
                self.G.nodes[state_id]['depth'] = 99
        
        self.logger.info("Depths recalculated for all nodes based on app entry points.")

    def add_online_transition(self, from_state_id: str, to_state_id: str, from_node_data: dict, to_node_data: dict, edge_data: dict):
        # 1. 添加或更新节点
        for state_id, node_data in [(from_state_id, from_node_data), (to_state_id, to_node_data)]:
            if state_id not in self.G:  # 新节点
                parent_depth = self.G.nodes.get(from_state_id, {}).get('depth', -1)
                self.G.add_node(
                    state_id,
                    **node_data,
                    base_ad_score=0.1,
                    visit_count=0,
                    depth=parent_depth + 1 if parent_depth != -1 else 0,
                    status='online_discovered'
                )
        
        # 2. 添加边
        if not self.G.has_edge(from_state_id, to_state_id):
            self.G.add_edge(from_state_id, to_state_id, **edge_data)

            # 检查是否可以更新目标节点的深度
            from_depth = self.G.nodes[from_state_id].get('depth', float('inf'))
            to_depth = self.G.nodes[to_state_id].get('depth', float('inf'))
            
            if from_depth + 1 < to_depth:   # 存在更小的 depth, propagate
                self.G.nodes[to_state_id]['depth'] = from_depth + 1
                self._propagate_depth_update_iterative(to_state_id)

    def _propagate_depth_update_iterative(self, start_node_id: str):
        queue = deque([start_node_id])
        in_queue = {start_node_id}
        
        while queue:
            current_id = queue.popleft()
            in_queue.remove(current_id)
            
            current_depth = self.G.nodes[current_id].get('depth', float('inf'))
            if current_depth == float('inf'): continue
            
            for neighbor_id in self.G.successors(current_id):
                neighbor_depth = self.G.nodes[neighbor_id].get('depth', float('inf'))
                if current_depth + 1 < neighbor_depth:
                    self.G.nodes[neighbor_id]['depth'] = current_depth + 1
                    if neighbor_id not in in_queue:
                        queue.append(neighbor_id)
                        in_queue.add(neighbor_id)

    def get_node_all_data(self, state_id: str) -> Dict[str, Any]:
        return self.G.nodes.get(state_id, {})

    def get_local_neighborhood(self, start_state_id: str, hops: int = 2) -> Dict[int, List[Dict]]:
        if start_state_id not in self.G:
            self.logger.warning(f"Start state {start_state_id} not found in the managed graph.")
            return {}
        neighborhood: Dict[int, List[Dict]] = {}
        queue = deque([(start_state_id, 0)])
        visited: Set[str] = {start_state_id}
        while queue:
            current_id, current_hop = queue.popleft()
            if current_hop >= hops:
                continue
            for neighbor_id in self.G.successors(current_id):
                if neighbor_id not in visited:
                    visited.add(neighbor_id)
                    next_hop = current_hop + 1
                    if next_hop not in neighborhood:
                        neighborhood[next_hop] = []
                    # 记录转移 event
                    edge_data = self.G.edges[current_id, neighbor_id]
                    event_str = "Unknown Action"
                    events_list = edge_data.get('events') 
                    if isinstance(events_list, list) and events_list:
                        first_event_dict = events_list[0]
                        event_str = first_event_dict.get('event_str', "Unknown Action")
                    node_data = self.get_node_all_data(neighbor_id)
                    base_score = node_data.get('base_ad_score', 0.1)
                    visits = node_data.get('visit_count', 0)
                    potential_score = base_score / (visits + 1)
                    # 记录关键信息用于构建 prompt
                    node_summary = {
                        "state_id": neighbor_id,
                        "activity": node_data.get('activity', 'UnknownActivity'),
                        "potential_score": potential_score,
                        "visited_count": visits,
                        "status": node_data.get('status', 'unknown'),
                        "triggering_event_str": event_str
                    }
                    neighborhood[next_hop].append(node_summary)
                    queue.append((neighbor_id, next_hop))
        # 没有记录 hop=0 的节点（当前节点）
        return neighborhood
    
    def update_visit(self, state_id: str):
        if state_id in self.G:
            self.G.nodes[state_id]['visit_count'] += 1

    def update_llm_ad_score(self, state_id: str, llm_observation_score: float, learning_rate: float = 0.2):
        # * 使用指数移动平均 (EMA) 更新 ad_score
        if state_id in self.G:
            old_score = self.G.nodes[state_id].get('base_ad_score', 0.1)
            new_score = (1 - learning_rate) * old_score + learning_rate * llm_observation_score
            self.G.nodes[state_id]['base_ad_score'] = new_score
            self.logger.info(f"Updated ad_score for ...{state_id[-6:]} (EMA): {old_score:.2f} -> {new_score:.2f}")
# endregion

class ContextManager:
    """
    封装 UTG 和 History，为LLM策略提供统一的接口
    负责：1. 更新 history & utg 2. 构建决策所需的Prompt。
    """
    def __init__(self, offline_utg_path: str = None, history_max_steps: int = 20, summary_json_path: str = None):
        self.utg_manager = UTGManager(offline_utg_path, summary_json_path)
        self.history_buffer = HistoryBuffer(max_steps=history_max_steps)
        self.logger = logging.getLogger(self.__class__.__name__)
        self.logger.info("ContextManager initialized.")
    
    def update_after_transition(self, old_state, new_state, event, ad_triggered: bool):
        """
        update utg and history after a transition.
        """
        # 1. 更新 UTG
        self.utg_manager.add_online_transition(
            old_state.state_str, new_state.state_str,
            old_state.to_dict(), new_state.to_dict(), event.to_dict()
        )
        self.utg_manager.update_visit(new_state.state_str)

        # 2. 更新 History
        self.history_buffer.add(
            old_state.state_str,
            event.get_event_str(old_state),
            new_state.state_str,
            ad_triggered
        )
        self.logger.info(f"Context updated for transition: ...{old_state.state_str[-6:]} -> ...{new_state.state_str[-6:]}")

    def build_prompt(self, current_state_id: str) -> str:
        """
        generate prompt based on history and utg information
        """
        history_entries = self.history_buffer.get_recent()
        # ! 不要 alert 了
        # alerts_str = self._format_alerts(history_entries)
        history_str = self._format_history(history_entries)
        map_str = self._format_local_map(current_state_id)
        prompt = f"""{map_str}\n{history_str}\n"""
        return prompt

    def _format_alerts(self, history: list, stagnation_steps: int = 15, loop_steps: int = 5, loop_threshold: int = 3) -> str:
        """从历史记录中提取告警信号并格式化。"""
        alerts = []
        # 信号1：探索停滞
        if len(history) >= stagnation_steps:
            if not any(step.get('ad_triggered') for step in history[-stagnation_steps:]):
                alerts.append(f"Alert: No ads have been triggered in the last {stagnation_steps} steps.")
        # 信号2：潜在循环
        if len(history) >= loop_steps:
            from collections import Counter
            recent_states = [step[0] for step in history[-loop_steps:]]
            state_counts = Counter(recent_states)
            for state_id, count in state_counts.items():
                if count >= loop_threshold:
                    alerts.append(f"Alert: Visited state ...{state_id[-6:]} {count} times recently.")
        
        header = "### System Alerts & Signals (from History)\n"
        if not alerts:
            return header + "No alerts."
        return header + "- " + "\n- ".join(alerts)

    def _truncate_event_str(self, event_str: str, max_len: int = 100) -> str:
        if len(event_str) <= max_len:
            return event_str
        half_len = max_len // 2 - 2
        return f"{event_str[:half_len]}...{event_str[-half_len:]}"

    def _format_history(self, history: list) -> str:
        """格式化历史记录部分。"""
        header = "#### Recent History (Dynamic Window)\n"
        if not history:
            return header + "No actions yet."
        
        history_lines = []
        for i, entry in enumerate(history):
            from_state_short = entry[0][-6:]
            to_state_short = entry[2][-6:]
            original_event_str = entry[1]
            ad_triggered = entry[3]
            truncated_event_str = self._truncate_event_str(original_event_str)
            line = (f"- Step {i+1}：【{from_state_short}】-> 【{to_state_short}】： {truncated_event_str}")
            if ad_triggered:
                line += " (AD!)"
            history_lines.append(line)
        return header + "\n".join(history_lines)

    def _format_local_map(self, current_state_id: str, hops: int = 2) -> str:
        """格式化邻域地图部分。"""
        neighborhood = self.utg_manager.get_local_neighborhood(current_state_id, hops)
        map_str = "#### Annotated Local Map (from UTG, 2-hop neighborhood)\n"
        
        current_data = self.utg_manager.get_node_all_data(current_state_id)
        visits = current_data.get('visit_count', 0)
        base_score = current_data.get('base_ad_score', 0.1)
        potential = base_score / (visits + 1)
        map_str += f"Current State【{current_state_id[-6:]}】 (visited: {visits} times), Potential AD Score: {potential:.2f}\n\n"

        if not neighborhood:
            map_str += "No known exits from this state in the UTG.\n"
        else:
            for hop, nodes in sorted(neighborhood.items()):
                # hops 现在从1开始
                map_str += f"**Reachable in {hop}-hop(s):**\n"
                for node in nodes:
                    event_str = node.get('triggering_event_str', 'Unknown Action')
                    map_str += (f"- State: 【{node['state_id'][-6:]}】, "
                                f"event: '{event_str}', "
                                f"potential AD score: {node['potential_score']:.2f} "
                                f"(visited: {node['visited_count']} times)\n")
        return map_str

# region test function
class MockState:
    """一个简化的、模拟DroidBot State的对象。"""
    def __init__(self, state_str, activity, package, view_tree_xml="<mock_xml/>"):
        self.state_str = state_str
        self.activity = activity
        self.package = package
        self.view_tree = view_tree_xml
        # DroidBot中，foreground_activity 格式为 package/activity
        self.foreground_activity = f"{package}/{activity}"

    def to_dict(self):
        return {"state_str": self.state_str, "activity": self.activity, "package": self.package}

class MockEvent:
    """一个简化的、模拟DroidBot Event的对象。"""
    def __init__(self, event_str):
        self.event_str = event_str

    def get_event_str(self, state=None):
        return self.event_str

    def to_dict(self):
        return {"event_str": self.event_str}

def test_simulation_with_alerts():
    """
    一个更完整的测试函数。
    - 使用一个更丰富的离线UTG。
    - 模拟在线循环行为以验证告警系统。
    """
    
    # --- 准备阶段 ---
    print("--- SETUP PHASE ---")
    utg_js_path = "test_utg.js"
    if os.path.exists(utg_js_path):
        os.remove(utg_js_path)

    # 1. 创建一个更丰富的虚拟 utg.js 离线文件
    offline_utg_content = {
        "nodes": [
            {"state_str": "state_A", "label": "MyLauncher\n<FIRST>", "activity": ".MyLauncher", "package": "com.example"},
            {"state_str": "state_B", "label": "MainActivity", "activity": ".MainActivity", "package": "com.example"},
            {"state_str": "state_C", "label": "SettingsActivity", "activity": ".SettingsActivity", "package": "com.example"},
            {"state_str": "state_E", "label": "ShopActivity", "activity": ".ShopActivity", "package": "com.example"}
        ],
        "edges": [
            {"from": "state_A", "to": "state_B", "events": [{"event_str": "Click AppIcon"}]},
            {"from": "state_B", "to": "state_C", "events": [{"event_str": "Click Settings"}]},
            {"from": "state_B", "to": "state_E", "events": [{"event_str": "Click Shop"}]}
        ]
    }
    with open(utg_js_path, "w") as f:
        f.write("var utg = \n" + json.dumps(offline_utg_content, indent=2))
    print(f"Created richer dummy offline file: {utg_js_path}")

    # --- 初始化 ---
    print("\n--- INITIALIZATION PHASE ---")
    context_manager = ContextManager(offline_utg_path=utg_js_path)

    # --- 模拟在线探索 ---
    print("\n\n--- SIMULATION PHASE ---")
    
    # 探索步骤的定义: (旧状态, 新状态, 事件, 是否发现广告)
    # D是新发现的节点, C<->D之间会形成循环
    simulation_steps = [
        (MockState("state_A", ".MyLauncher", "com.example"), MockState("state_B", ".MainActivity", "com.example"), MockEvent("Click AppIcon"), False),
        (MockState("state_B", ".MainActivity", "com.example"), MockState("state_C", ".SettingsActivity", "com.example"), MockEvent("Click Settings"), False),
        # 发现新节点D，并触发了广告
        (MockState("state_C", ".SettingsActivity", "com.example"), MockState("state_D", ".AboutActivity", "com.example", "<new_xml/>"), MockEvent("Click About"), True),
        # === 开始循环 ===
        (MockState("state_D", ".AboutActivity", "com.example"), MockState("state_C", ".SettingsActivity", "com.example"), MockEvent("BACK"), False),
        (MockState("state_C", ".SettingsActivity", "com.example"), MockState("state_D", ".AboutActivity", "com.example"), MockEvent("Click About"), False),
        (MockState("state_D", ".AboutActivity", "com.example"), MockState("state_C", ".SettingsActivity", "com.example"), MockEvent("BACK"), False),
    ]
    
    # 按顺序执行探索步骤
    for i, (old_s, new_s, event, ad_found) in enumerate(simulation_steps):
        print("\n" + "="*20 + f" Step {i+1}: {old_s.state_str[-1]} -> {new_s.state_str[-1]} " + "="*20)
        context_manager.update_after_transition(old_s, new_s, event, ad_triggered=ad_found)
        
        # 打印关键步骤的Prompt
        if i == 0: # 刚到达 B 时的Prompt
            prompt = context_manager.build_prompt(new_s.state_str)
            print("\n[PROMPT GENERATED AT STATE B]:")
            print(prompt)
        if i == 2: # 刚发现广告并到达 D 时的Prompt
            prompt = context_manager.build_prompt(new_s.state_str)
            print("\n[PROMPT GENERATED AT STATE D (after ad trigger)]:")
            print(prompt)
            print(f"\nVERIFICATION: base_ad_score for triggering State C is NOW {context_manager.utg_manager.get_node_all_data('state_C')['base_ad_score']:.2f}")


    # --- 验证告警 ---
    print("\n" + "="*25 + " FINAL ALERT VERIFICATION " + "="*25)
    # 在循环几次后，我们现在位于状态C，再次构建Prompt
    final_state_id = simulation_steps[-1][1].state_str
    final_prompt = context_manager.build_prompt(final_state_id)
    
    print(f"\nAfter the loop, Agent is at State {final_state_id[-1]}. Generating final prompt...")
    print("\n[FINAL PROMPT WITH ALERT]:")
    print(final_prompt)

    # --- 清理阶段 ---
    os.remove(utg_js_path)
    print(f"\n--- CLEANUP --- \nRemoved dummy file: {utg_js_path}")


# --- Constants ---
VLM_DEPLOYMENT_NAME = "gpt-4o-mini"
LLM_DEPLOYMENT_NAME = "gpt-4o-mini"
from openai import AzureOpenAI, APIError
import httpx
import base64

class LLMHelper:
    _instance = None
    def __new__(cls, api_key: str, azure_endpoint: str, output_dir: str):
        if cls._instance is None:
            cls._instance = super(LLMHelper, cls).__new__(cls)
            cls._instance.logger = logging.getLogger(cls.__name__)
            try:
                cls._instance.client = AzureOpenAI(api_key=api_key, api_version="2025-01-01-preview", azure_endpoint=azure_endpoint, timeout=httpx.Timeout(60.0, connect=10.0) )
                cls._instance.client.models.list()
                cls._instance.logger.info("Azure OpenAI client initialized successfully.")
            except APIError as e:
                cls._instance.logger.error(f"Failed to initialize Azure OpenAI client: {e}")
                raise ConnectionError("Could not connect to Azure OpenAI.") from e
            cls._instance.output_dir = output_dir
            cls._instance.usage_path = os.path.join(output_dir, "llm_usage_report.json")
            cls._instance.llm_cache_path = os.path.join(output_dir, "llm_cache.json")
            cls._instance.vlm_cache_path = os.path.join(output_dir, "vlm_cache.json")
            cls._instance.usage = {"total_tokens": 0, "queries": []}
            cls._instance.llm_cache = cls._instance._load_cache(cls._instance.llm_cache_path)
            cls._instance.vlm_cache = cls._instance._load_cache(cls._instance.vlm_cache_path)
        return cls._instance
    def _load_cache(self, cache_path: str) -> Dict:
        if os.path.exists(cache_path):
            try:
                with open(cache_path, 'r', encoding='utf-8') as f: return json.load(f)
            except (IOError, json.JSONDecodeError) as e: self.logger.warning(f"Could not load cache file {cache_path}: {e}")
        return {}
    def _save_cache(self, cache: Dict, cache_path: str):
        try:
            with open(cache_path, 'w', encoding='utf-8') as f: json.dump(cache, f, indent=2)
        except IOError as e: self.logger.error(f"Could not save cache file {cache_path}: {e}")
    def _update_usage(self, response_data, query_info: Dict):
        self.logger.info("have received response from LLM/VLM, updating usage report.")
        self.logger.info(f"self.usage_path: {self.usage_path}")
        if hasattr(response_data, 'usage') and response_data.usage:
            prompt_tokens, completion_tokens = response_data.usage.prompt_tokens, response_data.usage.completion_tokens
            total_tokens = prompt_tokens + completion_tokens
            self.usage['total_tokens'] += total_tokens
            query_info['usage'] = {'prompt_tokens': prompt_tokens, 'completion_tokens': completion_tokens, 'total_tokens': total_tokens}
            self.usage['queries'].append(query_info)
            try:
                with open(self.usage_path, "w", encoding='utf-8') as f: json.dump(self.usage, f, indent=2)
            except IOError as e: self.logger.error(f"Failed to write LLM usage report: {e}")
    def query_vlm(self, image_path: str) -> Optional[str]:
        if not os.path.exists(image_path):
            self.logger.error(f"VLM Query: Image path does not exist: {image_path}"); return None
        if image_path in self.vlm_cache:
            self.logger.info(f"VLM cache hit for: {os.path.basename(image_path)}"); return self.vlm_cache[image_path]
        vlm_prompt = "You are an expert mobile ad detector. Analyze this UI screenshot and label the element according to the following categories:\n[AD]: An advertisement that redirects externally or plays a third-party commercial. This includes buttons for playing videos or getting rewards that are supplementary to the app's main function, as these are typically rewarded ads.\n[POTENTIAL_AD]: Suspected to be an ad, but lacks conclusive evidence.\n[UI_ELEMENT]: A standard user interface component or an internal promotion for the app's own features (like upgrading to Pro/VIP).\nAfter labeling, provide a one-sentence description. Your entire response must be a single line. Do not add any extra explanations or paragraphs.\nExample:[AD] A banner ad promoting a third-party mobile game."
        # " \
        # "You are an expert mobile ad detector. Analyze this UI element screenshot. Label it as [AD], [POTENTIAL_AD], or [UI_ELEMENT]. Then, provide a one-sentence description. Example: '[AD] A banner for a food delivery service.' or '[UI_ELEMENT] A user profile icon.'"
        try:
            with open(image_path, "rb") as image_file: base64_image = base64.b64encode(image_file.read()).decode('utf-8')
            response = self.client.chat.completions.create(model=VLM_DEPLOYMENT_NAME, messages=[{"role": "user", "content": [{"type": "text", "text": vlm_prompt}, {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}]}], max_tokens=100)
            description = response.choices[0].message.content.strip()
            self._update_usage(response, {"type": "vlm", "prompt": vlm_prompt, "image": os.path.basename(image_path)})
            self.vlm_cache[image_path] = description; self._save_cache(self.vlm_cache, self.vlm_cache_path)
            return description
        except (APIError, IOError) as e: self.logger.error(f"VLM query failed for {image_path}: {e}"); return None

    def query_vlm_screenshot(self, image_path: str) -> Optional[str]:
        if not os.path.exists(image_path):
            self.logger.error(f"VLM Query: Image path does not exist: {image_path}")
            return None
        
        if image_path in self.vlm_cache:
            self.logger.info(f"VLM cache hit for: {os.path.basename(image_path)}")
            return self.vlm_cache[image_path]
        
        system_prompt = (
            "You are an Android advertisement analysis expert. Your task is to detect potential advertisement components from the numbered red bounding boxes in the provided screenshot."

            "Task Requirements:"
            "Identify which numbered components are likely advertisements based on these features:"
            "1. Contains a close/skip button"
            "2. Contains promotional text (e.g., \"Download\", \"Free\", \"Get Now\")"
            "3. Appears as a floating overlay"
            "4. Uses high-saturation colors (red, yellow, purple)"

            "Output Format:"
            "Return a JSON array of component numbers ordered by advertisement probability (most likely first). Only include components that are highly likely to be ads."

            "Example Output: [3, 1, 5]"

            "Additional Notes:"
            "- Do not include standard UI elements unless they show clear ad features"
            "- Only output the number list, no additional explanations"
        )

        try:
            with open(image_path, "rb") as image_file:
                base64_image = base64.b64encode(image_file.read()).decode('utf-8')
                
            response = self.client.chat.completions.create(
                model=VLM_DEPLOYMENT_NAME,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": [
                        {"type": "image_url", "image_url": {
                            "url": f"data:image/jpeg;base64,{base64_image}"
                        }}
                    ]}
                ],
                max_tokens=4096
            )
            
            description = response.choices[0].message.content.strip()

            self.logger.info(f"VLM response for {image_path}: {description}")
            
            self._update_usage(response, {
                "type": "vlm",
                "prompt": system_prompt,
                "image": os.path.basename(image_path)
            })
            
            self.vlm_cache[image_path] = description
            self._save_cache(self.vlm_cache, self.vlm_cache_path)
            
            return description
            
        except (APIError, IOError) as e:
            self.logger.error(f"VLM query failed for {image_path}: {e}")
            return None

    def query_vlm_for_view_descriptions(self, image_path: str) -> Optional[str]:
        """ Generate text for cv-mode view components.
        Returns:
            A JSON string representing a list of dictionaries, where each dictionary describes a component. Example:
            '[{"id": 1, "description": "A red button with text \'Download\'"},
              {"id": 2, "description": "An image of a game character"}]'
        """
        if not os.path.exists(image_path):
            self.logger.error(f"VLM Description Query: Image path does not exist: {image_path}")
            return None
        # cache 记录
        cache_key = f"{image_path}"
        if cache_key in self.vlm_cache:
            self.logger.info(f"VLM description cache hit for: {os.path.basename(image_path)}")
            return self.vlm_cache[cache_key]
        
        system_prompt = (
            "You are an expert Android UI analyst specializing in ad detection. Your task is to analyze the provided screenshot, "
            "which has several UI components marked with red numbered boxes."
            "\nFor each numbered component, provide a concise, one-sentence description of its visual content and any visible text."
            "\n**CRUCIAL TASK: AD-RELATED ANNOTATION**"
            "\nIf a component appears to be part of an advertisement, you MUST prepend the tag `[AD HINT]` to its description. "
            "Trigger this annotation if the component exhibits any of these features:"
            "\n- **Text Content:** Contains strong promotional keywords (e.g., 'Install', 'Download', 'Reward', 'Free', 'Open', 'Get', 'Claim', '领取', '奖励', '红包', '打开')."
            "\n- **Visual Cues:** Is a typical ad element like a close/skip button ('x'), a countdown timer, a gift box icon, or a 'Watch Video' play button."
            "\n- **Format & Style:** Looks like a banner, a full-screen pop-up (interstitial), or uses high-contrast, attention-grabbing colors that differ from the app's main theme."
            "\n**OUTPUT FORMAT**"
            "\nYour output MUST be a valid JSON array, where each object contains the 'id' (the number from the box) and 'description' (your analysis, with annotations if necessary)."
            "\nDo not include any explanations or text outside of the JSON array."
            "\n**EXAMPLE**"
            "\nFor an image with 3 components, where #2 and #3 are clearly ad-related:"
            "\n["
            '\n  {"id": 1, "description": "A large banner image showing a fantasy game scene."},\n'
            '  {"id": 2, "description": "[AD HINT] A green button with the text \'Install Now\'."},\n'
            '  {"id": 3, "description": "[AD HINT] A small grey \'x\' icon to close the pop-up."}\n'
            "]"
        )
        try:
            with open(image_path, "rb") as image_file:
                base64_image = base64.b64encode(image_file.read()).decode('utf-8')
            response = self.client.chat.completions.create(
                model=VLM_DEPLOYMENT_NAME,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": [
                        {"type": "image_url", "image_url": {
                            "url": f"data:image/jpeg;base64,{base64_image}"
                        }}
                    ]}
                ],
                max_tokens=4096,
                # response_format={"type": "json_object"} # 保证 JSON 格式输出
            )
            description = response.choices[0].message.content.strip()
            self._update_usage(response, {
                "type": "vlm",
                "prompt": system_prompt,
                "image": os.path.basename(image_path)
            })
            self.vlm_cache[cache_key] = description
            self._save_cache(self.vlm_cache, self.vlm_cache_path)
            return description
            
        except (APIError, IOError) as e:
            self.logger.error(f"VLM description query failed for {image_path}: {e}")
            return None

    def query_llm(self, prompt: str) -> Optional[str]:
        prompt_hash = str(hash(prompt))
        if prompt_hash in self.llm_cache: self.logger.info("LLM cache hit."); return self.llm_cache[prompt_hash]
        try:
            response = self.client.chat.completions.create(model=LLM_DEPLOYMENT_NAME, messages=[{"role": "system", "content": "You are a helpful and concise assistant."}, {"role": "user", "content": prompt}], max_tokens=150, temperature=0.1)
            result = response.choices[0].message.content.strip()
            self._update_usage(response, {"type": "llm", "prompt": prompt})
            self.llm_cache[prompt_hash] = result; self._save_cache(self.llm_cache, self.llm_cache_path)
            return result
        except APIError as e: self.logger.error(f"LLM query failed: {e}"); return None
    
    def query_llm_system_user(self, system_prompt: str, user_prompt: str) -> Optional[str]:
        prompt_hash = str(hash(user_prompt))
        if prompt_hash in self.llm_cache: self.logger.info("LLM cache hit."); return self.llm_cache[prompt_hash]
        try:
            response = self.client.chat.completions.create(model=LLM_DEPLOYMENT_NAME, messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}], max_tokens=4096, temperature=0.1)
            result = response.choices[0].message.content.strip()
            self._update_usage(response, {"type": "llm", "prompt": system_prompt + user_prompt})
            self.llm_cache[prompt_hash] = result; self._save_cache(self.llm_cache, self.llm_cache_path)
            return result
        except APIError as e: self.logger.error(f"LLM query failed: {e}"); return None


# if __name__ == "__main__":
#     logging.basicConfig(
#         level=logging.INFO,  # 在调试时可以改为 logging.DEBUG
#         format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
#         datefmt='%Y-%m-%d %H:%M:%S'
#     )
#     # test_static_knowledge_prompt()
#     test_simulation_with_alerts()
# endregion