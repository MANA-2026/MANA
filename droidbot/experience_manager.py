# azure_experience_manager.py

import json
import os
import logging
import numpy as np
from typing import List, Dict, Any, Optional

from openai import AzureOpenAI
from sklearn.metrics.pairwise import cosine_similarity
import httpx

from droidbot.device_state import DeviceState 
import faiss

class ExperienceManager:
    def __init__(self, db_path: str, api_key: str):
        """
        Manages experiences using Azure OpenAI for embeddings and vector similarity.

        Args:
            db_path (str): Path to the JSON file for the experience database.
            api_key (str): Your Azure OpenAI API key.
        """
        self.db_path = db_path
        self.deployment_name = "text-embedding-ada-002"
        self.logger = logging.getLogger(self.__class__.__name__)
        
        self.client = AzureOpenAI(
            api_key=api_key,
            api_version="2024-02-01", # 或您使用的API版本
            azure_endpoint=os.environ['GPT_API_URL'],
            timeout=30
        )
        self.logger.info("Azure OpenAI client initialized.")

        # 2. 加载经验数据库
        self.experiences = self._load_db()
        
        # 3. 将所有向量加载到 Numpy 数组中，以便快速进行相似度计算
        if self.experiences:
            self.experience_vectors = np.array([exp['screen_vector'] for exp in self.experiences])
            self.logger.info(f"Loaded {len(self.experiences)} experiences and their vectors.")
        else:
            self.experience_vectors = np.empty((0, 1536)) # ada-002 的向量维度是 1536
            self.logger.info("Experience database is empty.")

    def _load_db(self) -> List[Dict[str, Any]]:
        if os.path.exists(self.db_path):
            try:
                with open(self.db_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except (IOError, json.JSONDecodeError):
                self.logger.error(f"Could not read or parse db file at {self.db_path}")
                return []
        return []

    def _save_db(self):
        try:
            with open(self.db_path, 'w', encoding='utf-8') as f:
                json.dump(self.experiences, f, indent=2, ensure_ascii=False)
        except IOError as e:
            self.logger.error(f"Failed to save experience DB: {e}")

    def _get_embedding_from_azure(self, text: str) -> Optional[np.ndarray]:
        """Generates an embedding for a single text string using Azure API."""
        try:
            response = self.client.embeddings.create(
                input=[text], # API需要一个列表
                model=self.deployment_name
            )
            return np.array(response.data[0].embedding)
        except Exception as e:
            self.logger.error(f"Failed to get embedding from Azure: {e}")
            return None

    def _get_screen_fingerprint(self, state: DeviceState) -> str:
        """
        Creates a HIERARCHICAL textual representation of a device state, 
        preserving nesting relationships.
        """
        if not state or not state.views:
            return ""
        view_map = {view['view_str']: view for view in state.views}
        root_view = state.views[0]
        visited = set()
        fingerprint_parts = self._build_fingerprint_recursive(root_view, state.views, visited)
        fingerprint = f"Activity:{state.foreground_activity} | {' '.join(fingerprint_parts)}"
        
        return fingerprint[:8192] # 因为结构更复杂，可以适当增加最大长度限制

    def _build_fingerprint_recursive(self, current_view: Dict, all_views: List[Dict], visited: set) -> List[str]:
        """
        A recursive helper to build the fingerprint string part by part.
        """
        view_str = current_view.get('view_str')
        if not current_view or view_str in visited:
            return []

        visited.add(view_str)
        
        parts = []
        class_name = (current_view.get('class') or '').split('.')[-1]  # 添加空值检查
        
        resource_id = current_view.get('resource_id')
        res_id = resource_id.split('/')[-1] if resource_id else ''
        text_content = current_view.get('text') or current_view.get('content_description') or ''
        text = text_content[:50] if text_content else ''
        
        is_meaningful_node = res_id or text or current_view.get('clickable')
        
        node_description = ""
        if is_meaningful_node:
            desc_parts = [class_name]
            if res_id: desc_parts.append(f"ResID:{res_id}")
            if text: desc_parts.append(f'Text:"{text.replace(" ", "_")[:20]}"') 
            node_description = f"[{' '.join(desc_parts)}]"

        child_fingerprints = []
        children_indices = current_view.get('children', [])
        if children_indices:
            for child_index in children_indices:
                if 0 <= child_index < len(all_views):
                    child_view = all_views[child_index]
                    child_fingerprints.extend(self._build_fingerprint_recursive(child_view, all_views, visited))

        final_parts = []
        if node_description:
            if child_fingerprints:
                final_parts.append(f"{node_description} contains {{ {' '.join(child_fingerprints)} }}")
            else:
                final_parts.append(node_description)
        else:
            final_parts.extend(child_fingerprints)
            
        return final_parts

    def add_experience(self, starting_state: DeviceState, summary: str):
        """Adds a new experience to the database."""
        if not summary or not starting_state:
            self.logger.warning("Attempted to add an experience with no summary or state.")
            return

        fingerprint = self._get_screen_fingerprint(starting_state)
        if not fingerprint:
            self.logger.warning("Could not generate a valid fingerprint for the state.")
            return

        vector = self._get_embedding_from_azure(fingerprint)
        if vector is None:
            self.logger.error("Failed to generate vector, cannot add experience.")
            return
            
        new_experience = {
            "summary": summary,
            "screen_fingerprint": fingerprint, # 保存原始指纹以供调试
            "screen_vector": vector.tolist() # JSON需要列表格式
        }

        # 更新内存中的数据
        self.experiences.append(new_experience)
        if self.experience_vectors.size == 0:
            self.experience_vectors = np.array([vector])
        else:
            self.experience_vectors = np.vstack([self.experience_vectors, vector])
        
        # 保存到文件
        self._save_db()
        self.logger.info(f"Successfully added a new experience: '{summary}'")

    def get_relevant_experiences(self, current_state: DeviceState, num_experiences: int = 3, min_similarity: float = 0.7) -> List[str]:
        """
        Finds the most relevant experience summaries for the current state.
        """
        if len(self.experiences) == 0:
            return []
        query_fingerprint = self._get_screen_fingerprint(current_state)
        if not query_fingerprint:
            return []
        query_vector = self._get_embedding_from_azure(query_fingerprint)
        if query_vector is None:
            return []

        scores = cosine_similarity(query_vector.reshape(1, -1), self.experience_vectors)
        
        scored_experiences = sorted(
            zip(scores[0], self.experiences), 
            key=lambda x: x[0], 
            reverse=True
        )

        relevant_summaries = []
        for score, experience in scored_experiences:
            if len(relevant_summaries) >= num_experiences:
                break
            if score >= min_similarity:
                self.logger.info(f"Found relevant experience (score: {score:.4f}): '{experience['summary']}'")
                relevant_summaries.append(experience['summary'])

        return relevant_summaries
    

    def get_relevant_experiences_ann(self, current_state, num_experiences=3, min_similarity=0.7):
        if len(self.experiences) == 0:
            return []
        query_fingerprint = self._get_screen_fingerprint(current_state)
        if not query_fingerprint:
            return []
        query_vector = self._get_embedding_from_azure(query_fingerprint)
        if query_vector is None:
            return []

        dim = query_vector.shape[0]
        index = faiss.IndexFlatIP(dim) 
        index.add(self.experience_vectors.astype('float32'))

        k = min(num_experiences * 5, len(self.experiences))
        D, I = index.search(query_vector.astype('float32').reshape(1, -1), k)

        relevant_summaries = []
        for score, idx in zip(D[0], I[0]):
            if len(relevant_summaries) >= num_experiences:
                break
            if score >= min_similarity:
                relevant_summaries.append(self.experiences[idx]['summary'])
                self.logger.info(f"Found relevant experience (score: {score:.4f}): '{self.experiences[idx]['summary']}'")

        return relevant_summaries
