"""
第一部分：TS-GNN 路由机制独立对比实验。

这个脚本只服务论文/中期报告中的“第一部分：动态路由路径选择”。
它不评估 FRER、不评估复制消除、不评估业务流级调度，避免和第二部分混在一起。

输出内容：
    1. 训练收敛曲线：
       - TS-GNN-Router 平均奖励随训练轮次变化；
       - 如果 TensorBoard 日志中存在 EvalSP/SuccessRate 和 EvalSP/OnTimeRate，
         同时绘制评估成功率与按时送达率。
    2. 不同节点速度下的算法对比折线图：
       - 路由成功率；
       - 平均端到端时延；
       - 按时送达率。
    3. 不同网络负载下的算法对比折线图：
       - 路由成功率；
       - 平均端到端时延；
       - 按时送达率。

对比算法只包含：
    TS-GNN-Router, Greedy, Shortest-Hop, AODV-like
"""

import argparse
import csv
import json
import os
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

from stage1_routing.baseline_routing import BaselineRoutingAgent, BaselineType
from stage1_routing.enhanced_routing_env import EnhancedRoutingEnv, ServiceClass
from stage1_routing.ts_gnn_router import TSGNNRouterAgent

# 解决中文标题/坐标轴乱码；如果系统没有微软雅黑，会依次尝试后面的字体。
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# =========================
# 第一部分独立实验配置区
# =========================
STAGE1_CONFIG = {
    # None 表示自动使用 experiments 下最新的 ts_gnn_router_* 实验。
    "experiment_dir": None,
    "checkpoint_name": "final_model.pth",

    # 每个参数点、每个算法评估多少轮。中期前可先用 50，正式图建议 100 或 200。
    "num_episodes": 100,

    # 节点速度 sweep：横轴为节点移动速度 / m·s^-1。
    "speed_values": [10, 15, 20, 25, 30],

    # 网络负载 sweep：横轴为背景业务到达率，只用于说明队列拥塞对路径选择的影响。
    "load_values": [0.1, 0.3, 0.5, 0.7, 0.9],

    # None 表示 runs/stage1_routing_compare/<timestamp>
    "output_dir": None,

    # 折线图风格，尽量接近用户给的 MATLAB 风格。
    "figure_dpi": 300,
    "moving_average_window": 50,
}


ALGORITHMS = {
    "TS_GNN_ROUTER": {
        "label": "TS-GNN-Router",
        "color": "#E41A1C",
        "marker": "o",
    },
    "GREEDY": {
        "label": "Greedy",
        "color": "#377EB8",
        "marker": "+",
    },
    "SHORTEST_HOP": {
        "label": "Shortest-Hop",
        "color": "#FFB000",
        "marker": "x",
    },
    "AODV_LIKE": {
        "label": "AODV-like",
        "color": "#4DAF4A",
        "marker": "s",
    },
}

BASELINE_TYPE_MAP = {
    "GREEDY": BaselineType.GREEDY.value,
    "SHORTEST_HOP": BaselineType.SHORTEST_HOP.value,
    "AODV_LIKE": BaselineType.AODV_LIKE.value,
}


def find_latest_experiment(script_dir: str, prefix: str = "ts_gnn_router_") -> Optional[str]:
    """查找最新训练实验目录。"""
    experiments_dir = os.path.join(script_dir, "experiments")
    if not os.path.isdir(experiments_dir):
        return None

    candidates = [
        os.path.join(experiments_dir, name)
        for name in os.listdir(experiments_dir)
        if name.startswith(prefix) and os.path.isdir(os.path.join(experiments_dir, name))
    ]
    return sorted(candidates)[-1] if candidates else None


def load_config(config_path: str) -> Tuple[Dict, Dict]:
    """读取训练保存的 config.json，返回环境配置和智能体配置。"""
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    env_config = dict(config["env_config"])
    if isinstance(env_config.get("service_class"), str):
        env_config["service_class"] = ServiceClass[env_config["service_class"]]
    agent_config = dict(config.get("agent_config", {}))
    return env_config, agent_config


def moving_average(values: List[float], window: int) -> np.ndarray:
    """计算滑动平均，训练曲线用它平滑随机拓扑带来的波动。"""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return arr
    window = max(1, min(int(window), len(arr)))
    kernel = np.ones(window, dtype=np.float64) / window
    return np.convolve(arr, kernel, mode="valid")


def read_tensorboard_scalars(log_dir: str, tags: List[str]) -> Dict[str, Tuple[List[int], List[float]]]:
    """读取 TensorBoard scalar。

    如果当前环境没有安装 tensorboard，或者日志不存在，就返回空字典。
    """
    try:
        from tensorboard.backend.event_processing import event_accumulator
    except Exception:
        return {}

    if not os.path.isdir(log_dir):
        return {}

    scalars: Dict[str, Tuple[List[int], List[float]]] = {}
    for root, _, files in os.walk(log_dir):
        if not any(name.startswith("events.out.tfevents") for name in files):
            continue
        try:
            ea = event_accumulator.EventAccumulator(root)
            ea.Reload()
        except Exception:
            continue
        available_tags = set(ea.Tags().get("scalars", []))
        for tag in tags:
            if tag not in available_tags:
                continue
            events = ea.Scalars(tag)
            scalars[tag] = ([int(item.step) for item in events], [float(item.value) for item in events])
    return scalars


def plot_line_chart(path: str,
                    x_values: List[float],
                    series: Dict[str, List[float]],
                    title: str,
                    xlabel: str,
                    ylabel: str,
                    ylim: Optional[Tuple[float, float]] = None) -> None:
    """绘制第一部分统一折线图。"""
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    for algo_name, y_values in series.items():
        style = ALGORITHMS.get(algo_name, {})
        ax.plot(
            x_values,
            y_values,
            label=style.get("label", algo_name),
            color=style.get("color", None),
            marker=style.get("marker", "o"),
            linewidth=1.5,
            markersize=5,
            markerfacecolor="none" if style.get("marker") == "o" else None,
        )

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.35)
    ax.legend(frameon=True, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=int(STAGE1_CONFIG["figure_dpi"]), bbox_inches="tight")
    plt.close(fig)


def plot_training_convergence(experiment_dir: str, output_dir: str) -> List[str]:
    """绘制训练收敛曲线。"""
    saved_paths: List[str] = []
    stats_path = os.path.join(experiment_dir, "training_stats.npy")
    log_dir = os.path.join(experiment_dir, "logs")
    window = int(STAGE1_CONFIG["moving_average_window"])

    if os.path.exists(stats_path):
        stats = np.load(stats_path, allow_pickle=True).item()
        rewards = [float(v) for v in stats.get("episode_rewards", [])]
        if rewards:
            smooth = moving_average(rewards, window)
            x = list(range(window - 1, window - 1 + len(smooth)))
            path = os.path.join(output_dir, "stage1_training_reward.png")
            fig, ax = plt.subplots(figsize=(7.2, 5.2))
            ax.plot(x, smooth, color="#E41A1C", marker="o", markevery=max(1, len(x) // 8),
                    markerfacecolor="none", linewidth=1.5, markersize=5, label="TS-GNN-Router")
            ax.set_title("TS-GNN-Router Training Reward")
            ax.set_xlabel("训练轮次")
            ax.set_ylabel(f"平均奖励 (window={window})")
            ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.35)
            ax.legend(frameon=True, loc="best")
            fig.tight_layout()
            fig.savefig(path, dpi=int(STAGE1_CONFIG["figure_dpi"]), bbox_inches="tight")
            plt.close(fig)
            saved_paths.append(path)

    tb_scalars = read_tensorboard_scalars(
        log_dir,
        ["EvalSP/SuccessRate", "EvalSP/OnTimeRate", "Train/Reward"],
    )
    if "EvalSP/SuccessRate" in tb_scalars or "EvalSP/OnTimeRate" in tb_scalars:
        path = os.path.join(output_dir, "stage1_training_eval_rates.png")
        fig, ax = plt.subplots(figsize=(7.2, 5.2))
        if "EvalSP/SuccessRate" in tb_scalars:
            steps, values = tb_scalars["EvalSP/SuccessRate"]
            ax.plot(steps, values, color="#E41A1C", marker="o", markerfacecolor="none",
                    linewidth=1.5, markersize=5, label="成功率")
        if "EvalSP/OnTimeRate" in tb_scalars:
            steps, values = tb_scalars["EvalSP/OnTimeRate"]
            ax.plot(steps, values, color="#377EB8", marker="+",
                    linewidth=1.5, markersize=6, label="按时送达率")
        ax.set_title("TS-GNN-Router Evaluation During Training")
        ax.set_xlabel("训练轮次")
        ax.set_ylabel("比例")
        ax.set_ylim(0, 1.05)
        ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.35)
        ax.legend(frameon=True, loc="best")
        fig.tight_layout()
        fig.savefig(path, dpi=int(STAGE1_CONFIG["figure_dpi"]), bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(path)

    return saved_paths


def run_one_episode(env: EnhancedRoutingEnv,
                    gnn_agent: TSGNNRouterAgent,
                    algorithm_name: str) -> Dict[str, object]:
    """在当前环境状态下运行一个算法的一次 source->destination 路由。"""
    total_reward = 0.0
    info = {"reason": "unknown", "delay": 0.0, "hops": 0.0}
    path = [int(env.current_node)]

    baseline_agent = None
    if algorithm_name in BASELINE_TYPE_MAP:
        baseline_agent = BaselineRoutingAgent(BASELINE_TYPE_MAP[algorithm_name], env)

    for _ in range(env.max_steps):
        if algorithm_name == "TS_GNN_ROUTER":
            obs = env.prepare_decision_observation()
            action = gnn_agent.select_action(obs, training=False)
        else:
            mask = env.get_action_mask()
            action = baseline_agent.select_action(None, mask, training=False)

        _, reward, done, info = env.step(int(action), return_state=False)
        total_reward += float(reward)
        path.append(int(env.current_node))
        if done:
            break

    if baseline_agent is not None:
        baseline_agent.reset()

    return {
        "reward": float(total_reward),
        "delay": float(info.get("delay", 0.0)),
        "hops": float(info.get("hops", 0.0)),
        "reason": str(info.get("reason", "unknown")),
        "path": path,
    }


def evaluate_algorithms(env_config: Dict,
                        agent_config: Dict,
                        checkpoint_path: str,
                        num_episodes: int,
                        seed_offset: int = 0) -> Dict[str, Dict[str, float]]:
    """在同一批拓扑快照上公平评估四种第一阶段路由算法。"""
    env = EnhancedRoutingEnv(env_config)
    gnn_agent = TSGNNRouterAgent(agent_config)
    gnn_agent.load(checkpoint_path)

    raw_results = {name: [] for name in ALGORITHMS.keys()}

    for episode in range(max(1, int(num_episodes))):
        np.random.seed(int(seed_offset) + episode)
        env.reset()
        snapshot = env.get_snapshot()

        for algorithm_name in ALGORITHMS.keys():
            env.load_snapshot(snapshot)
            raw_results[algorithm_name].append(run_one_episode(env, gnn_agent, algorithm_name))

    aggregated: Dict[str, Dict[str, float]] = {}
    for algorithm_name, runs in raw_results.items():
        success = sum(1 for item in runs if item["reason"] in {"success", "timeout_success"})
        on_time = sum(1 for item in runs if item["reason"] == "success")
        aggregated[algorithm_name] = {
            "success_rate": success / max(len(runs), 1),
            "on_time_rate": on_time / max(len(runs), 1),
            "avg_delay": float(np.mean([item["delay"] for item in runs])) if runs else 0.0,
            "std_delay": float(np.std([item["delay"] for item in runs])) if runs else 0.0,
            "avg_hops": float(np.mean([item["hops"] for item in runs])) if runs else 0.0,
            "avg_reward": float(np.mean([item["reward"] for item in runs])) if runs else 0.0,
        }
    return aggregated


def run_sweep(base_env_config: Dict,
              agent_config: Dict,
              checkpoint_path: str,
              values: List[float],
              sweep_mode: str,
              num_episodes: int) -> Dict[str, Dict[str, List[float]]]:
    """运行速度或负载参数扫描。"""
    metrics = {
        name: {
            "success_rate": [],
            "avg_delay": [],
            "on_time_rate": [],
            "avg_hops": [],
            "avg_reward": [],
        }
        for name in ALGORITHMS.keys()
    }

    for idx, value in enumerate(values):
        env_config = dict(base_env_config)
        if sweep_mode == "speed":
            env_config["node_speed_range"] = (float(value), float(value))
        elif sweep_mode == "load":
            env_config["enable_queue_dynamics"] = True
            env_config["queue_bg_arrival_rate"] = float(value)
        else:
            raise ValueError("sweep_mode must be 'speed' or 'load'")

        print(f"\n[{sweep_mode}] 参数点 {value} | episodes={num_episodes}")
        results = evaluate_algorithms(
            env_config=env_config,
            agent_config=agent_config,
            checkpoint_path=checkpoint_path,
            num_episodes=num_episodes,
            seed_offset=idx * 10000,
        )
        for algorithm_name, stats in results.items():
            for metric_name in metrics[algorithm_name].keys():
                metrics[algorithm_name][metric_name].append(float(stats[metric_name]))
            print(
                f"  {ALGORITHMS[algorithm_name]['label']}: "
                f"Success={stats['success_rate']:.2%}, "
                f"On-time={stats['on_time_rate']:.2%}, "
                f"Delay={stats['avg_delay']:.2f}ms"
            )
    return metrics


def write_sweep_csv(path: str,
                    values: List[float],
                    sweep_mode: str,
                    metrics: Dict[str, Dict[str, List[float]]]) -> None:
    """保存 sweep 明细为 CSV。"""
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sweep_mode", "value", "algorithm", "success_rate", "on_time_rate", "avg_delay", "avg_hops", "avg_reward"])
        for value_idx, value in enumerate(values):
            for algorithm_name in ALGORITHMS.keys():
                row_metrics = metrics[algorithm_name]
                writer.writerow([
                    sweep_mode,
                    value,
                    algorithm_name,
                    row_metrics["success_rate"][value_idx],
                    row_metrics["on_time_rate"][value_idx],
                    row_metrics["avg_delay"][value_idx],
                    row_metrics["avg_hops"][value_idx],
                    row_metrics["avg_reward"][value_idx],
                ])


def plot_sweep(output_dir: str,
               values: List[float],
               metrics: Dict[str, Dict[str, List[float]]],
               sweep_mode: str) -> List[str]:
    """绘制一个 sweep 的三张折线图。"""
    if sweep_mode == "speed":
        xlabel = "节点移动速度 / m·s$^{-1}$"
        prefix = "speed"
        title_prefix = "Node Speed"
    else:
        xlabel = "背景业务到达率 / 网络负载"
        prefix = "load"
        title_prefix = "Network Load"

    saved = []
    plot_specs = [
        ("success_rate", "路由成功率", "Routing Success Rate", (0, 1.05)),
        ("avg_delay", "平均端到端时延 / ms", "Average End-to-End Delay", None),
        ("on_time_rate", "按时送达率", "On-time Delivery Rate", (0, 1.05)),
    ]
    for metric_name, ylabel, title_metric, ylim in plot_specs:
        series = {algo: metrics[algo][metric_name] for algo in ALGORITHMS.keys()}
        path = os.path.join(output_dir, f"stage1_{prefix}_{metric_name}.png")
        plot_line_chart(
            path=path,
            x_values=values,
            series=series,
            title=f"{title_metric} vs {title_prefix}",
            xlabel=xlabel,
            ylabel=ylabel,
            ylim=ylim,
        )
        saved.append(path)
    return saved


def main() -> None:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_experiment = STAGE1_CONFIG["experiment_dir"] or find_latest_experiment(script_dir)

    parser = argparse.ArgumentParser(description="第一部分 TS-GNN 路由算法独立对比实验")
    parser.add_argument("--experiment-dir", type=str, default=default_experiment)
    parser.add_argument("--checkpoint-name", type=str, default=STAGE1_CONFIG["checkpoint_name"],
                        choices=["final_model.pth", "best_model.pth"])
    parser.add_argument("--episodes", type=int, default=int(STAGE1_CONFIG["num_episodes"]))
    parser.add_argument("--speed-values", type=str, default=",".join(str(v) for v in STAGE1_CONFIG["speed_values"]))
    parser.add_argument("--load-values", type=str, default=",".join(str(v) for v in STAGE1_CONFIG["load_values"]))
    parser.add_argument("--output-dir", type=str, default=STAGE1_CONFIG["output_dir"])
    parser.add_argument("--skip-training-curve", action="store_true")
    parser.add_argument("--skip-speed", action="store_true")
    parser.add_argument("--skip-load", action="store_true")
    args = parser.parse_args()

    if not args.experiment_dir or not os.path.isdir(args.experiment_dir):
        raise FileNotFoundError("未找到实验目录，请先训练模型或传入 --experiment-dir")

    config_path = os.path.join(args.experiment_dir, "config.json")
    checkpoint_path = os.path.join(args.experiment_dir, "checkpoints", args.checkpoint_name)
    if not os.path.exists(checkpoint_path) and args.checkpoint_name == "final_model.pth":
        checkpoint_path = os.path.join(args.experiment_dir, "checkpoints", "best_model.pth")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"未找到模型文件: {checkpoint_path}")

    env_config, agent_config = load_config(config_path)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or os.path.join(script_dir, "runs", "stage1_routing_compare", timestamp)
    os.makedirs(output_dir, exist_ok=True)

    print("\nStage-1 routing comparison")
    print("=" * 72)
    print(f"Experiment: {args.experiment_dir}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Episodes per point: {args.episodes}")
    print(f"Output: {output_dir}")

    saved_figures: List[str] = []
    summary: Dict[str, object] = {
        "experiment_dir": args.experiment_dir,
        "checkpoint_path": checkpoint_path,
        "episodes": int(args.episodes),
        "algorithms": [ALGORITHMS[name]["label"] for name in ALGORITHMS.keys()],
    }

    if not args.skip_training_curve:
        saved_figures.extend(plot_training_convergence(args.experiment_dir, output_dir))

    if not args.skip_speed:
        speed_values = [float(item) for item in args.speed_values.split(",") if item.strip()]
        speed_metrics = run_sweep(env_config, agent_config, checkpoint_path, speed_values, "speed", args.episodes)
        write_sweep_csv(os.path.join(output_dir, "stage1_speed_sweep.csv"), speed_values, "speed", speed_metrics)
        saved_figures.extend(plot_sweep(output_dir, speed_values, speed_metrics, "speed"))
        summary["speed_values"] = speed_values
        summary["speed_metrics"] = speed_metrics

    if not args.skip_load:
        load_values = [float(item) for item in args.load_values.split(",") if item.strip()]
        load_metrics = run_sweep(env_config, agent_config, checkpoint_path, load_values, "load", args.episodes)
        write_sweep_csv(os.path.join(output_dir, "stage1_load_sweep.csv"), load_values, "load", load_metrics)
        saved_figures.extend(plot_sweep(output_dir, load_values, load_metrics, "load"))
        summary["load_values"] = load_values
        summary["load_metrics"] = load_metrics

    summary_path = os.path.join(output_dir, "stage1_routing_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\nSaved figures:")
    for path in saved_figures:
        print(f"  {path}")
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
