from __future__ import annotations

from dataclasses import dataclass

from ecsg.schema import ECSG


@dataclass
class ConvergenceConfig:
    """
    收敛判定配置。

    设计目标：
    - 不靠固定轮数硬停
    - 尽量根据 backbone 稳定性、gap 是否关闭、信息增益是否衰减来停
    """
    min_iterations: int = 1
    max_iterations: int = 4

    stop_if_no_gap: bool = True
    stop_if_backbone_stable_rounds: int = 2
    stop_if_low_new_info_gain: bool = True
    low_new_info_gain_threshold: float = 0.05
    stop_if_no_new_clusters: bool = False

    require_nonempty_backbone: bool = True


class ECSGConvergenceChecker:
    """
    第一版 ECSG 收敛检查器。

    判断依据：
    1. 是否已经超过 max_iterations
    2. backbone 是否连续稳定
    3. gap slots 是否关闭
    4. 新信息增益是否足够低
    5. 是否出现“没有新 cluster / 没有有效更新”
    """

    def __init__(self, config: ConvergenceConfig | None = None):
        self.config = config or ConvergenceConfig()

    def should_stop(
        self,
        ecsg: ECSG,
        iteration: int,
        prev_ecsg: ECSG | None = None,
    ) -> tuple[bool, dict]:
        """
        返回:
        - stop: 是否停止
        - info: 解释性诊断信息
        """
        info = {
            "iteration": iteration,
            "max_iterations_reached": False,
            "backbone_stable": False,
            "gap_closed": False,
            "low_new_info_gain": False,
            "no_effective_update": False,
            "reason": [],
        }

        # 0) 安全上限
        if iteration >= self.config.max_iterations:
            info["max_iterations_reached"] = True
            info["reason"].append("max_iterations_reached")
            return True, info

        # 1) 前几轮不轻易停
        if iteration < self.config.min_iterations:
            info["reason"].append("below_min_iterations")
            return False, info

        # 2) backbone 非空约束
        if self.config.require_nonempty_backbone and not ecsg.backbone:
            info["reason"].append("empty_backbone_continue")
            return False, info

        # 3) gap 是否关闭
        if self.config.stop_if_no_gap and len(ecsg.gap_slots) == 0:
            info["gap_closed"] = True
            info["reason"].append("gap_closed")

        # 4) backbone 是否稳定
        stable_rounds = self._count_stable_backbone_rounds(ecsg, prev_ecsg=prev_ecsg)
        if stable_rounds >= self.config.stop_if_backbone_stable_rounds:
            info["backbone_stable"] = True
            info["reason"].append(f"backbone_stable_{stable_rounds}_rounds")

        # 5) 新信息增益是否很低
        new_info_gain = self.estimate_new_info_gain(ecsg, prev_ecsg=prev_ecsg)
        info["new_info_gain"] = new_info_gain
        if (
            self.config.stop_if_low_new_info_gain
            and new_info_gain <= self.config.low_new_info_gain_threshold
        ):
            info["low_new_info_gain"] = True
            info["reason"].append("low_new_info_gain")

        # 6) 是否无有效更新
        no_effective_update = self._detect_no_effective_update(ecsg)
        if self.config.stop_if_no_new_clusters and no_effective_update:
            info["no_effective_update"] = True
            info["reason"].append("no_effective_update")

        # 停止逻辑
        stop = False

        # 较强收敛：gap 关了 + backbone 稳
        if info["gap_closed"] and info["backbone_stable"]:
            stop = True

        # 中等收敛：gap 关了 + 新信息增益很低
        elif info["gap_closed"] and info["low_new_info_gain"]:
            stop = True

        # 兜底：backbone 稳 + 新信息增益很低
        elif info["backbone_stable"] and info["low_new_info_gain"]:
            stop = True

        # 可选：根本没更新
        elif info["no_effective_update"]:
            stop = True

        return stop, info

    def estimate_new_info_gain(
        self,
        ecsg: ECSG,
        prev_ecsg: ECSG | None = None,
    ) -> float:
        """
        估计当前轮带来的“新信息增益”。

        第一版定义：
        - 新增 cluster 数
        - 新增 edge 数
        - backbone 变化量
        - gap 缩减量

        最终压到 [0,1]。
        """
        if prev_ecsg is None:
            # 第一轮默认信息增益较高
            return 1.0 if ecsg.clusters else 0.0

        prev_cluster_ids = set(prev_ecsg.clusters.keys())
        curr_cluster_ids = set(ecsg.clusters.keys())
        new_clusters = len(curr_cluster_ids - prev_cluster_ids)

        prev_edges = {(e.src, e.dst, e.edge_type) for e in prev_ecsg.edges}
        curr_edges = {(e.src, e.dst, e.edge_type) for e in ecsg.edges}
        new_edges = len(curr_edges - prev_edges)

        prev_backbone = set(prev_ecsg.backbone)
        curr_backbone = set(ecsg.backbone)
        backbone_change = self._set_change_ratio(prev_backbone, curr_backbone)

        prev_gaps = set(prev_ecsg.gap_slots)
        curr_gaps = set(ecsg.gap_slots)
        gap_reduction = max(0.0, (len(prev_gaps) - len(curr_gaps)) / max(len(prev_gaps), 1))

        score = (
            0.35 * min(1.0, new_clusters / 3.0)
            + 0.20 * min(1.0, new_edges / 5.0)
            + 0.20 * backbone_change
            + 0.25 * gap_reduction
        )
        return self._clip01(score)

    def summarize_convergence(
        self,
        ecsg: ECSG,
        iteration: int,
        prev_ecsg: ECSG | None = None,
    ) -> dict:
        stop, info = self.should_stop(ecsg=ecsg, iteration=iteration, prev_ecsg=prev_ecsg)
        summary = {
            "stop": stop,
            "iteration": iteration,
            "num_clusters": len(ecsg.clusters),
            "num_edges": len(ecsg.edges),
            "backbone": list(ecsg.backbone),
            "gap_slots": list(ecsg.gap_slots),
            "diagnostics": info,
        }
        return summary

    def _count_stable_backbone_rounds(
        self,
        ecsg: ECSG,
        prev_ecsg: ECSG | None = None,
    ) -> int:
        """
        第一版 backbone 稳定计数：
        - 如果有 prev_ecsg，就先比较当前与上一轮
        - 再结合 history 中最近记录做一个保守估计
        """
        stable_rounds = 0

        if prev_ecsg is not None:
            if list(prev_ecsg.backbone) == list(ecsg.backbone):
                stable_rounds += 1

        # 结合 history 里的 backbone_after / backbone
        recent_backbones = []
        for h in ecsg.history[-3:]:
            if "backbone_after" in h:
                recent_backbones.append(h["backbone_after"])
            elif "backbone" in h:
                recent_backbones.append(h["backbone"])

        if len(recent_backbones) >= 2:
            if recent_backbones[-1] == recent_backbones[-2]:
                stable_rounds += 1

        return stable_rounds

    def _detect_no_effective_update(self, ecsg: ECSG) -> bool:
        """
        看最近一次 update 是否几乎没产生变化。
        """
        if not ecsg.history:
            return False

        last = ecsg.history[-1]
        if last.get("stage") != "update":
            return False

        attach_count = int(last.get("attach_count", 0))
        spawn_count = int(last.get("spawn_count", 0))
        merged_count = int(last.get("merged_count", 0))
        num_new_passages = int(last.get("num_new_passages", 0))

        if num_new_passages == 0:
            return True

        if attach_count == 0 and spawn_count == 0 and merged_count == 0:
            return True

        return False

    @staticmethod
    def _set_change_ratio(a: set[str], b: set[str]) -> float:
        if not a and not b:
            return 0.0
        return len(a ^ b) / max(len(a | b), 1)

    @staticmethod
    def _clip01(x: float) -> float:
        return max(0.0, min(1.0, x))
