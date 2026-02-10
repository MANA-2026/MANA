# offline_clean_experiences.py

import json
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from droidbot.paths import EXPERIENCE_DB_PATH

DB_PATH = EXPERIENCE_DB_PATH 
SIMILARITY_THRESHOLD = 0.95
MAX_KEEP_PER_CLUSTER = 1

def load_db(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def save_db(db, path):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(db, f, indent=2, ensure_ascii=False)

def prune_experiences(experiences):
    if not experiences:
        return []

    vectors = np.array([exp['screen_vector'] for exp in experiences])
    n = len(vectors)
    to_keep = [True] * n

    # 计算余弦相似度矩阵
    sim_matrix = cosine_similarity(vectors)

    for i in range(n):
        if not to_keep[i]:
            continue
        for j in range(i+1, n):
            if sim_matrix[i, j] >= SIMILARITY_THRESHOLD:
                to_keep[j] = False

    pruned_experiences = [exp for k, exp in enumerate(experiences) if to_keep[k]]
    return pruned_experiences

if __name__ == "__main__":
    db = load_db(DB_PATH)
    print(f"Original experience count: {len(db)}")
    
    db_pruned = prune_experiences(db)
    print(f"After pruning: {len(db_pruned)}")

    save_db(db_pruned, DB_PATH)
    print("Pruning completed and saved.")
