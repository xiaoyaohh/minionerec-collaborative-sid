# Public study export: retained experiment logic; see NOTICE and docs/provenance.md.
"""单目标下一商品推荐的 Recall@K 与 NDCG@K。"""

import math


def compute_ranking_metrics(
    recommendations,
    target_item_ids,
    ks=(1, 3, 5, 10, 20, 50),
):
    """对全部输入历史求平均，每条历史只有一个真实下一商品。

    recommendations: 外层按历史排列，内层按排名排列；每个候选字典
        至少含字符串 item_id。generate_recommendations 返回的 score 不参与
        指标计算，也不会在这里重新排序。
    target_item_ids: 与外层逐条对应的字符串商品ID列表。
    ks: 要评测的正整数K；每条推荐列表都必须至少包含 max(ks) 个商品。

    返回 {"num_examples": int, "Recall@K": float, "NDCG@K": float, ...}。
    所有历史均计入分母，未命中的历史贡献0。单目标下 Recall 等于 HR。
    """
    if not isinstance(recommendations, (list, tuple)) or not recommendations:
        raise ValueError("推荐结果必须是非空的历史结果列表")
    if not isinstance(target_item_ids, (list, tuple)):
        raise ValueError("真实目标必须是与历史逐条对应的商品ID列表")
    if len(recommendations) != len(target_item_ids):
        raise ValueError("推荐结果条数与真实目标条数不同")
    if not isinstance(ks, (list, tuple)) or not ks:
        raise ValueError("ks必须是非空的正整数列表或元组")
    if any(type(k) is not int or k <= 0 for k in ks):
        raise ValueError("每个K都必须是正整数")
    if len(set(ks)) != len(ks):
        raise ValueError("ks中的K不能重复")

    k_values = sorted(ks)
    max_k = max(k_values)
    recall_sums = {k: 0.0 for k in k_values}
    ndcg_sums = {k: 0.0 for k in k_values}

    for history_index, (ranked_items, target) in enumerate(
        zip(recommendations, target_item_ids)
    ):
        if not isinstance(target, str) or not target:
            raise ValueError(f"第{history_index}条历史的真实商品ID必须是非空字符串")
        if not isinstance(ranked_items, (list, tuple)):
            raise ValueError(f"第{history_index}条历史的推荐结果不是候选列表")
        if len(ranked_items) < max_k:
            raise ValueError(
                f"第{history_index}条历史只有{len(ranked_items)}个候选，"
                f"无法评测K={max_k}"
            )

        seen_items = set()
        target_rank = None
        # 排名从1开始。继续检查整行，避免命中后遗漏后面的非法或重复候选。
        for rank, candidate in enumerate(ranked_items, start=1):
            if not isinstance(candidate, dict) or "item_id" not in candidate:
                raise ValueError(f"第{history_index}条历史的第{rank}名缺少商品ID")
            item_id = candidate["item_id"]
            if not isinstance(item_id, str) or not item_id:
                raise ValueError(f"第{history_index}条历史的第{rank}名商品ID无效")
            if item_id in seen_items:
                raise ValueError(f"第{history_index}条历史包含重复商品：{item_id}")
            seen_items.add(item_id)
            if item_id == target:
                target_rank = rank

        if target_rank is None:
            continue

        # 单目标的理想DCG为1，因此这里的折损值就是本行NDCG贡献。
        rank_discount = 1.0 / math.log2(target_rank + 1)
        for k in k_values:
            if target_rank <= k:
                recall_sums[k] += 1.0
                ndcg_sums[k] += rank_discount

    num_examples = len(recommendations)
    result = {"num_examples": num_examples}
    for k in k_values:
        result[f"Recall@{k}"] = recall_sums[k] / num_examples
        result[f"NDCG@{k}"] = ndcg_sums[k] / num_examples
    return result
