"""
@File: run_pettingzoo_connect_four$.py
@Author: 10045
@Date: 2025/8/5
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================
import argparse, itertools, json, logging, random
from collections import defaultdict
from textwrap import dedent
from typing import Any, Callable, List

import matplotlib.pyplot as plt
import numpy as np
from pettingzoo.classic import connect_four_v3 as cf_env

try:                           # OpenAI 包的新旧命名兼容
    from langchain_openai import ChatOpenAI
except ImportError:
    from langchain_community.chat_models import ChatOpenAI

# ---------------- Matplotlib 全局排版 --------------------------------
plt.rcParams.update({
    "figure.dpi"      : 300,
    "font.family"     : "serif",
    "font.serif"      : ["Times New Roman", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "axes.linewidth"  : 1.0,
    "axes.labelsize"  : 10,
    "axes.titlesize"  : 11,
    "xtick.labelsize" : 9,
    "ytick.labelsize" : 9,
    "legend.fontsize" : 9,
    "lines.linewidth" : 1.2,
    "savefig.bbox"    : "tight",
})

# ---------------- logging -------------------------------------------
logger = logging.getLogger("psro")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)-8s | %(message)s")

# ===================================================================
#                      CONSTANTS  &  UTILITIES
# ===================================================================
N_ACTIONS = 7        # 七列
def _sample(policy: Callable, obs): return int(policy(obs))

# ===================================================================
#                  EVALUATE  TWO  POLICIES  (环境仿真)
# ===================================================================
def evaluate_matchup(a: Callable, b: Callable, rollouts: int = 100,
                     *, rng=random) -> tuple[float, float]:
    tot_a = tot_b = 0.0
    for _ in range(rollouts):
        env = cf_env.env(render_mode=None); env.reset(seed=rng.randint(0, 2**32-1))
        ra = rb = 0.0
        for agent in env.agent_iter():
            obs, r, term, trunc, _ = env.last()
            if agent == "player_0": ra += r
            else:                   rb += r
            if term or trunc:
                env.step(None); continue
            act = _sample(a if agent=="player_0" else b, obs)
            env.step(act)
        tot_a += ra; tot_b += rb
    return tot_a/rollouts, tot_b/rollouts

# ===================================================================
#                 Baseline / Heuristic Strategies
# ===================================================================
def _const(col:int):
    def _p(_): return col
    _p.__name__ = f"always_{col}"; return _p
always_0 = _const(0)

def uniform_random(obs):
    mask = obs["action_mask"] if isinstance(obs,dict) else obs[1]
    return int(random.choice(np.nonzero(mask)[0]))
uniform_random.__name__ = "uniform_random"

def center_first(obs):
    mask = obs["action_mask"] if isinstance(obs,dict) else obs[1]
    if mask[3]: return 3
    return uniform_random(obs)
center_first.__name__ = "center_first"

def edge_first(obs):
    mask = obs["action_mask"] if isinstance(obs,dict) else obs[1]
    edges = [0,6]; legal = [c for c in edges if mask[c]]
    if legal: return int(random.choice(legal))
    return uniform_random(obs)
edge_first.__name__ = "edge_first"

BASELINES: List[Callable] = [uniform_random, center_first, edge_first]

# ===================================================================
#                     Best-Response utilities
# ===================================================================
CANDIDATES = BASELINES + [always_0]

def analytic_br(sigma: np.ndarray, pool: List[Callable],
                payoff: dict[tuple[int,int],float], rollouts:int)->Callable:
    evs=[]
    for idx,c in enumerate(CANDIDATES):
        ci=-(idx+1); row=[]
        for j,s in enumerate(pool):
            key=(ci,j)
            if key not in payoff:
                ra,rb=evaluate_matchup(c,s,rollouts)
                payoff[key]=ra; payoff[(j,key)]=rb
            row.append(payoff[key])
        evs.append(float(np.dot(sigma,row)))
    best=CANDIDATES[int(np.argmax(evs))]
    logger.debug("Analytic BR=%s",best.__name__); return best

_LLM_PROMPT = dedent("""
    You are to output a **column-selection heuristic** for Connect Four
    that best responds to the opponent meta-strategy (frequencies shown).
    Opponent frequencies:
    ```json
    {dist_json}
    ```
    Return ONLY JSON:
    {{
      "name": "snake_case_name",
      "probabilities": [p0,p1,p2,p3,p4,p5,p6]  # length 7, sums to 1
    }}
""")

def _parse_llm(txt:str):
    try:
        obj=json.loads(txt.strip())
        p=np.asarray(obj["probabilities"],dtype=float)
        if p.size!=7: return None
        p/=p.sum(); return obj.get("name","llm_policy"),p
    except: return None

def llm_br(meta_json:str, τ:float)->Callable|None:
    llm=ChatOpenAI(model="gpt-4o-mini",temperature=τ)
    resp=llm.invoke(_LLM_PROMPT.format(dist_json=meta_json))
    parsed=_parse_llm(resp.content)
    if parsed is None: return None
    name,prob=parsed
    def _pol(obs,* ,_p=prob):
        mask=obs["action_mask"] if isinstance(obs,dict) else obs[1]
        legal=np.nonzero(mask)[0]; norm=_p[legal]/_p[legal].sum()
        return int(random.choices(legal,weights=norm,k=1)[0])
    _pol.__name__=name; return _pol

# ===================================================================
#                        AlphaRank helpers
# ===================================================================
def alpha_rank(M:np.ndarray, λ:float=5.0)->np.ndarray:
    k=M.shape[0]; P=np.zeros((k,k))
    for i in range(k):
        for j in range(k):
            if i!=j: P[i,j]=np.exp(λ*(M[j,i]-M[i,j]))
    P/=np.where(P.sum(1,keepdims=True)==0,1,P.sum(1,keepdims=True))
    w,v=np.linalg.eig(P.T); vec=np.abs(np.real(v[:,np.argmin(np.abs(w-1))]))
    return vec/vec.sum() if vec.sum() else np.full(k,1/k)

def entropy(p:np.ndarray)->float:
    p=p[p>1e-12]; return float(-(p*np.log2(p)).sum()) if p.size else 0.0

# ===================================================================
#                             PSRO LOOP
# ===================================================================
def psro(iters:int=8, rollouts:int=100, λ0:float=5.0, λ_decay:float=0.995,
         τ:float=0.3, plot:str="psro_connect_four.png", tol:float=1e-3,
         patience:int=3, br:str="analytic", seed:int|None=None):
    if seed is not None:
        random.seed(seed); np.random.seed(seed)

    pool=BASELINES[:]; payoff={}; log=defaultdict(list)
    prev_sigma=None; λ=λ0; stable=0

    for t in range(iters):
        k=len(pool); M=np.zeros((k,k))
        for i,j in itertools.combinations(range(k),2):
            if (i,j) not in payoff:
                ra,rb=evaluate_matchup(pool[i],pool[j],rollouts)
                payoff[(i,j)],payoff[(j,i)]=ra,rb
            ra=payoff[(i,j)]; M[i,j],M[j,i]=ra,payoff[(j,i)]
        sigma=alpha_rank(M,λ)
        logger.info("Iter %2d | λ=%.3f | σ=%s",t,λ,np.round(sigma,3))

        # log
        log["iter"].append(t)
        log["entropy"].append(entropy(sigma))
        delta=np.inf if prev_sigma is None else float(
            np.abs(np.pad(prev_sigma,(0,max(0,len(sigma)-len(prev_sigma))))-sigma).sum())
        log["delta_sigma"].append(delta); prev_sigma=sigma.copy()
        stable=stable+1 if delta<tol else 0
        log["meta_payoff"].append(float(sigma@M@sigma.T))

        meta_json=json.dumps({s.__name__:sigma[i] for i,s in enumerate(pool)},indent=2)
        if br=="analytic": new_pol=analytic_br(sigma,pool,payoff,rollouts)
        else:
            new_pol=llm_br(meta_json,τ)
            if new_pol is None:
                logger.warning("LLM BR fallback → analytic.")
                new_pol=analytic_br(sigma,pool,payoff,rollouts)
        pool.append(new_pol); λ*=λ_decay
        if stable>=patience:
            logger.info("Early stop: Δσ<%.1e for %d rounds.",tol,patience); break

    # metrics & plot
    import pandas as pd
    df=pd.DataFrame(log); df.to_csv("psro_metrics.csv",index=False)

    fig,(axL,axR)=plt.subplots(1,2,figsize=(16,6))
    ln1=axL.plot(df["iter"],df["entropy"],marker="o",label="Entropy")[0]
    axL.set_xlabel("Iteration"); axL.set_ylabel("Entropy H(σ)"); axL.grid(ls=":",lw=0.6)
    axL_t=axL.twinx()
    ln2=axL_t.plot(df["iter"],df["delta_sigma"],ls="--",c="tab:red",marker="s",label="|Δσ|₁")[0]
    axL_t.set_ylabel("|Δσ|₁",color="tab:red"); axL_t.tick_params(axis="y",colors="tab:red")
    axL.legend(handles=[ln1,ln2],loc="upper left",frameon=False)

    axR.plot(df["iter"],df["meta_payoff"],marker="^",c="tab:green")
    axR.axhline(0,color="gray",lw=0.7,ls=":")
    axR.set_xlabel("Iteration"); axR.set_ylabel("σᵀ M σ"); axR.grid(ls=":",lw=0.6)

    fig.suptitle(f"PSRO-AlphaRank on Connect-Four (BR={br}, rollouts={rollouts})",
                 y=1.05,fontsize=11)
    fig.tight_layout(); fig.savefig(plot,dpi=300)
    logger.info("Saved metrics → psro_metrics.csv & %s",plot)

# ===================================================================
#                                CLI
# ===================================================================
if __name__ == "__main__":
    p=argparse.ArgumentParser("PSRO-AlphaRank demo (Connect-Four)")
    p.add_argument("--iters",type=int,default=8)
    p.add_argument("--rollouts",type=int,default=100)
    p.add_argument("--lambda0",type=float,default=5.0)
    p.add_argument("--lambda-decay",type=float,default=0.995)
    p.add_argument("--temperature",type=float,default=0.3)
    p.add_argument("--plot",default="psro_connect_four.png")
    p.add_argument("--tol",type=float,default=1e-3)
    p.add_argument("--patience",type=int,default=3)
    p.add_argument("--br",choices=["analytic","llm"],default="analytic")
    p.add_argument("--seed",type=int)
    a=p.parse_args()
    psro(a.iters,a.rollouts,a.lambda0,a.lambda_decay,
         a.temperature,a.plot,a.tol,a.patience,a.br,a.seed)
