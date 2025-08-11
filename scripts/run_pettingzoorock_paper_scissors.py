from __future__ import annotations
import argparse, json, logging, math, random, itertools, inspect
from collections import defaultdict
from textwrap import dedent
from typing import Callable, Any

import numpy as np
import matplotlib.pyplot as plt
from pettingzoo.classic import rps_v2

try:
    from langchain_openai import ChatOpenAI      # 优先新包
except ImportError:
    from langchain_community.chat_models import ChatOpenAI

# --------------  Matplotlib 全局排版 ---------------------------
plt.rcParams.update({
    "figure.dpi"       : 300,
    "font.family"      : "serif",
    "font.serif"       : ["Times New Roman", "STIXGeneral"],
    "mathtext.fontset" : "stix",
    "axes.linewidth"   : 1.0,
    "axes.labelsize"   : 10,
    "axes.titlesize"   : 11,
    "xtick.labelsize"  : 9,
    "ytick.labelsize"  : 9,
    "legend.fontsize"  : 9,
    "lines.linewidth"  : 1.2,
    "savefig.bbox"     : "tight",
})

# ---------------- logging --------------------------------------
logger = logging.getLogger("psro")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
)

# ==============================================================
#                 CONSTANTS & BASIC UTILITIES
# ==============================================================
ACTION_TO_INT = {"rock": 0, "paper": 1, "scissors": 2}
INT_TO_ACTION = {v: k for k, v in ACTION_TO_INT.items()}

PAYOFF_MATRIX = np.array(
    [[ 0, -1,  1],
     [ 1,  0, -1],
     [-1,  1,  0]], dtype=float
)

def _sample_action(policy: Callable, obs):
    act = policy(obs)
    return ACTION_TO_INT[act] if isinstance(act, str) else int(act)

# ==============================================================
#               EVALUATE  TWO  POLICIES
# ==============================================================
def evaluate_matchup(
    strat_a: Callable, strat_b: Callable, rollouts: int = 200, *, rng=random
) -> tuple[float, float]:
    """
    Returns (mean_reward_player0, mean_reward_player1) over `rollouts` episodes.
    1) 若策略带 __prob__ → 解析期望
    2) 若两者都是“无状态单参函数” → 向量化采样
    3) 否则完整环境仿真
    """
    # ---- 1) 解析 ----
    dist_a = getattr(strat_a, "__prob__", None)
    dist_b = getattr(strat_b, "__prob__", None)
    if (dist_a is not None) and (dist_b is not None):
        ra = float(np.dot(dist_a, PAYOFF_MATRIX @ dist_b))
        return ra, -ra

    # ---- 2) 向量化采样 ----
    stateless = (
        inspect.isfunction(strat_a) and strat_a.__code__.co_argcount == 1 and
        inspect.isfunction(strat_b) and strat_b.__code__.co_argcount == 1
    )
    if stateless:
        a_actions = [_sample_action(strat_a, None) for _ in range(rollouts)]
        b_actions = [_sample_action(strat_b, None) for _ in range(rollouts)]
        ra = sum(PAYOFF_MATRIX[a][b] for a, b in zip(a_actions, b_actions))
        return ra / rollouts, -ra / rollouts

    # ---- 3) 环境仿真 ----
    tot_a = tot_b = 0.0
    for _ in range(rollouts):
        env = rps_v2.env(render_mode=None); env.reset()
        ra = rb = 0.0
        for agent in env.agent_iter():
            obs, r, term, trunc, _ = env.last()
            if agent == "player_0": ra += r
            else:                   rb += r
            if term or trunc:
                env.step(None); continue
            act = _sample_action(strat_a if agent == "player_0" else strat_b, obs)
            env.step(act)
        tot_a += ra; tot_b += rb
    return tot_a / rollouts, tot_b / rollouts

# ==============================================================
#                        AlphaRank utils
# ==============================================================
def alpha_rank(M: np.ndarray, λ: float = 5.0) -> np.ndarray:
    k = M.shape[0]
    P = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            if i != j:
                P[i, j] = math.exp(λ * (M[j, i] - M[i, j]))
    P /= np.where(P.sum(1, keepdims=True)==0, 1, P.sum(1, keepdims=True))
    w, v = np.linalg.eig(P.T)
    vec = np.abs(np.real(v[:, np.argmin(np.abs(w-1))]))
    return vec/vec.sum() if vec.sum() else np.full(k, 1/k)

def shannon_entropy(p: np.ndarray) -> float:
    p = p[p > 1e-12]
    return float(-(p*np.log2(p)).sum()) if p.size else 0.0

# ==============================================================
#              Baselines & Tit-for-Tat
# ==============================================================
def _make_const_policy(action: str):
    def _pol(_): return action
    _pol.__name__ = f"always_{action}"
    _pol.__prob__ = np.eye(3)[ACTION_TO_INT[action]]
    return _pol

always_rock, always_paper, always_scissors = map(_make_const_policy,
                                                 ["rock","paper","scissors"])

def uniform_random(_): return random.choice(["rock","paper","scissors"])
uniform_random.__prob__ = np.full(3, 1/3); uniform_random.__name__ = "uniform_random"

class TitForTat:
    """同时支持 dict(obs_history) 和 ndarray/标量 obs"""
    def __init__(self): self._opp=None; self.__name__="tit_for_tat"
    def __call__(self, obs):
        if isinstance(obs, dict):
            hist = obs.get("action_history");
            if hist: self._opp = int(hist[-1][1])
        elif obs is not None:
            val = int(np.asarray(obs));
            if val in (0,1,2): self._opp = val
        return INT_TO_ACTION[self._opp] if self._opp is not None \
               else random.choice(["rock","paper","scissors"])

BASELINES = [always_rock, always_paper, always_scissors,
             uniform_random, TitForTat()]

# ==============================================================
#                     Best-Response utilities
# ==============================================================
def analytic_best_response(
    sigma: np.ndarray, pool: list[Callable],
    payoff: dict[tuple[int,int], float], rollouts: int
) -> Callable:
    cands=[always_rock,always_paper,always_scissors]; exp=[]
    for idx,c in enumerate(cands):
        ci=-(idx+1); row=[]
        for j,s in enumerate(pool):
            key=(ci,j)
            if key not in payoff:
                ra,rb=evaluate_matchup(c,s,rollouts)
                payoff[key]=ra; payoff[(j,key)]=rb
            row.append(payoff[key])
        exp.append(float(np.dot(sigma,row)))
    best=cands[int(np.argmax(exp))]; logger.debug("Analytic BR=%s",best.__name__)
    return best

_LLM_PROMPT = dedent("""
    You are to output a pure (prob≈1) best-response for Rock-Paper-Scissors.
    Zero-sum payoff: rock beats scissors (+1) etc.
    Opponent frequencies:
    ```json
    {dist_json}
    ```
    Return ONLY JSON:
    {{
      "name": "snake_case",
      "probabilities": {{"rock": float,"paper": float,"scissors": float}}
    }}
""")

def _parse_llm(text:str):
    try:
        obj=json.loads(text.strip())
        p=np.array([obj["probabilities"][k] for k in ("rock","paper","scissors")],dtype=float)
        p/=p.sum(); return obj.get("name","llm_policy"),p
    except: return None

def llm_best_response(meta_json:str, τ:float)->Callable|None:
    llm=ChatOpenAI(model="gpt-4o-mini",temperature=τ)
    resp=llm.invoke(_LLM_PROMPT.format(dist_json=meta_json))
    parsed=_parse_llm(resp.content)
    if parsed is None: return None
    name,prob=parsed
    def _pol(_obs,*,_p=prob,_r=random):
        return _r.choices(["rock","paper","scissors"],weights=_p,k=1)[0]
    _pol.__name__=name; _pol.__prob__=prob
    return _pol

# ==============================================================
#                          PSRO LOOP
# ==============================================================
def psro(
    iters:int=10, rollouts:int=200,
    λ0:float=5.0, λ_decay:float=0.997,
    τ:float=0.2, plot:str="psro_run.png",
    tol:float=1e-3, patience:int=3,
    br:str="analytic", zero_sum:bool=False,
    seed:int|None=None,
):
    if seed is not None:
        random.seed(seed); np.random.seed(seed)

    pool=BASELINES[:]; payoff:dict[tuple[int,int],float]={}
    log:dict[str,list[Any]]=defaultdict(list)
    prev_sigma=None; λ=λ0; stable=0

    for t in range(iters):
        k=len(pool); M=np.zeros((k,k))
        for i,j in itertools.combinations(range(k),2):
            if (i,j) not in payoff:
                ra,rb=evaluate_matchup(pool[i],pool[j],rollouts)
                payoff[(i,j)],payoff[(j,i)]=ra,rb
            ra=payoff[(i,j)]
            M[i,j],M[j,i]=(ra,-ra) if zero_sum else (ra,payoff[(j,i)])
        sigma=alpha_rank(M,λ)
        logger.info("Iter %2d | λ=%.3f | σ=%s",t,λ,np.round(sigma,3))

        log["iter"].append(t)
        log["entropy"].append(shannon_entropy(sigma))
        delta=np.inf if prev_sigma is None else float(np.abs(
              np.pad(prev_sigma,(0,max(0,len(sigma)-len(prev_sigma))))-sigma).sum())
        log["delta_sigma"].append(delta); prev_sigma=sigma.copy()
        stable=stable+1 if delta<tol else 0
        log["meta_payoff"].append(float(sigma@M@sigma.T))

        meta_json=json.dumps({s.__name__:sigma[i] for i,s in enumerate(pool)},indent=2)
        if br=="analytic":
            new_pol=analytic_best_response(sigma,pool,payoff,rollouts)
        else:
            new_pol=llm_best_response(meta_json,τ)
            if new_pol is None or getattr(new_pol,"__prob__",np.array([0])).max()<0.9:
                logger.warning("LLM BR fallback → analytic.")
                new_pol=analytic_best_response(sigma,pool,payoff,rollouts)
        pool.append(new_pol); λ*=λ_decay
        if stable>=patience:
            logger.info("Early-stop: Δσ<%.1e for %d rounds.",tol,patience); break

    # ---------------- 可视化 ----------------
    import pandas as pd
    df=pd.DataFrame(log); df.to_csv("psro_metrics.csv",index=False)

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(16, 6))
    # —— (a) Entropy & Δσ ——
    ln1 = axL.plot(df["iter"], df["entropy"], marker="o",
                   label="Entropy")[0]
    axL.set_xlabel("Iteration"); axL.set_ylabel("Entropy $H(\\sigma)$")
    axL.grid(ls=":", lw=0.6)

    axL_t = axL.twinx()
    ln2 = axL_t.plot(df["iter"], df["delta_sigma"], ls="--", c="tab:red",
                     marker="s", label=r"$\|\Delta\sigma\|_{1}$")[0]
    axL_t.set_ylabel(r"$\|\Delta\sigma\|_{1}$", color="tab:red")
    axL_t.tick_params(axis="y", colors="tab:red")
    axL.legend(handles=[ln1, ln2], loc="upper left", frameon=False)

    # —— (b) Meta-payoff ——
    axR.plot(df["iter"], df["meta_payoff"], marker="^", c="tab:green")
    axR.axhline(0, color="gray", lw=0.7, ls=":")
    axR.set_xlabel("Iteration"); axR.set_ylabel(r"$\sigma^{\top} M \sigma$")
    axR.grid(ls=":", lw=0.6)

    fig.suptitle(f"PSRO-AlphaRank  (BR={br}, rollouts={rollouts})",
                 y=1.05, fontsize=11)
    fig.tight_layout()
    fig.savefig(plot, dpi=300)
    logger.info("Saved metrics → psro_metrics.csv & %s", plot)

# ==============================================================
#                           CLI
# ==============================================================
if __name__ == "__main__":
    p = argparse.ArgumentParser("PSRO-AlphaRank demo")
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--rollouts", type=int, default=200)
    p.add_argument("--lambda0", type=float, default=5.0)
    p.add_argument("--lambda-decay", type=float, default=0.997)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--plot", default="psro_run.png")
    p.add_argument("--tol", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--br", choices=["analytic","llm"], default="analytic")
    p.add_argument("--zero-sum", action="store_true")
    p.add_argument("--seed", type=int)
    a=p.parse_args()
    psro(a.iters,a.rollouts,a.lambda0,a.lambda_decay,
         a.temperature,a.plot,a.tol,a.patience,
         a.br,a.zero_sum,a.seed)