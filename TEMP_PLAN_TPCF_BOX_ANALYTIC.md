# Box tpCF 解析 RR 计算执行计划

交接执行者。仓库根目录为 `/mnt/xiaodong/xiaoliang/software/LSS_python`，下文源码路径均相对该目录。调研基线为 `f52d20b`，工作区当前干净。这是临时规划，尚未实施。执行前查看工作区现状，保留用户已有修改。

本计划落地 `TEMP_PLAN_MCF_BOX_PERIODIC.md` 第 1 节的遗留项：无 Random catalog 的解析估计量独立脚本。

## 0. 用户已确认的边界

- 新脚本支持 mark 权重模式，复用 `cal_MCF_box` 的 `--with_weight` / weight_token / `prepare_box_catalog` 流水线。
- 为解析结果建立独立的 xismu 结果对象，先完成读取、写入和 `integrate_tpcf` 一类计算；不触碰现有 `xismu` 类的既有计算行为，不触碰 AP 变换。审查后用户确认：沿用单套直方图设计，为 `xismu_analytic` 与原版 `xismu` 同步增加 `self.with_weight` 属性，让 `save()` 默认继承读取时的权重模式。
- 本次交付为规划文档与实施代码；审查修复项见第 5 节。

## 1. 目标与范围

- 新增 `bin/cal_MCF_box_analytic`：周期盒、无 Random catalog 的 tpCF 解析计算。DD 用 Corrfunc 周期计数，RR 由均匀期望解析给出，估计量为

  ξ(s, μ) = DD / RR_analytic − 1。

  该估计量唯一：Landy–Szalay 中把 DR、RR 全部取均匀期望后严格退化为上式（三个归一化比率在期望下相等，交叉项相消），无需也无法区分"LS 还是 Peebles"。
- 解析 RR 仅在 periodic 且 `smax < min(boxsize)/2` 时精确（最小镜像间隔矢量严格均匀、计数球完整落在镜像盒内）。脚本不提供非周期模式，`smax ≥ min(boxsize)/2` 直接拒绝。`--periodic` 旗标因此不存在，周期性是方法前提，写入帮助文本。
- 权重模式下加权与不加权两套直方图同一次运行内给出（`DDnpairs` 恒有，`with_weight` 时追加 `DDwpairs`），与 `cal_tpCF_from_pairs` 的键风格一致。
- DD 计数完全复用现有 `run_tpCF(..., run_parts=["DD"], periodic=True, boxsize=...)` 通路；不改 `tpcf.py::run_tpCF`、不改 `corrfunc.py`。
- 串行单机脚本。MPI 版、AP 兼容、`convert_tpcf` 接入均不在本次范围（见第 6 节）。

## 2. 数学定义

### 2.1 解析 RR

两独立均匀点的最小镜像间隔矢量逐轴独立且在 `[-L_i/2, L_i/2)` 上严格均匀；当 `smax < min(L_i)/2` 时半径 smax 的球完全落在镜像盒内，任意分离空间区域 A 的配对概率精确等于 `Vol(A)/V_box`。无任何 wrap 修正项。

s–μ 单元体积（Corrfunc theory 模式 μ 为分离矢量与 z 轴夹角的余弦，`mu_max=1.0`、μ bin 在 [0,1) 均匀；公式按 μ = |cosθ| 写，南北两半球各贡献 2π·Δμ）：

```
V_bin(s_i, μ_j) = (4π/3) · Δμ_j · (s_{i+1}^3 − s_i^3)
```

期望配对数（非加权整数计数期望，加权为 pair_product 权重和期望；实施时 A1 实测核定：Corrfunc autocorr 直方图按有序对计数，两方向各一次、自配对一次，因此无额外 1/2 因子）：

```
RR_analytic(s_i, μ_j) = norm_d1d2 · V_bin / V_box
norm_d1d2 = N(N−1)                非加权
norm_d1d2 = (Σw)² − Σw²            加权
```

与 `cal_tpCF_from_pairs` 的 `norm_d1d2` 完全同构：加权与非加权共用同一公式，单位权重时两者相等。

### 2.2 估计量与特殊 bin

- ξ = (DD/norm)/(RR_analytic/norm) − 1，均匀 catalog 期望为 0。
- `smin = 0` 时 DD 首 bin 含 N 个自配对，处理镜像 `cal_tpCF_from_pairs`：`npairs[0,0]` 减去 N；加权时 `npairs × weightavg` 已不含自配对权重，不重复减。A1 实测核定：Corrfunc DDsmu 不把精确零距离的非自配对称入直方图，行为与现行 LS 路径一致。自配对判断严格用 `DD_result["smin"][0] == 0.0`（不加容差）：Corrfunc 在极小正 `smin`（如 1e-11）下已排除自配对，沿用 `< 1e-10` 容差会错误再减 N。
- `smin = 0` 时首 bin 为 `[0, Δs)`，体积非零，`RR_analytic[0,0] > 0`；`tpCF[0,0]` 按正常比值给出（DD 已剔除自配对）。正常分箱下所有 bin 的 RR 均大于零；仅当出现零体积的退化 bin（严格递增 sedges 下不会发生）时才约定该 bin 置 0.0。
- 任意严格递增 sedges 天然支持；`s_{i+1}^3 − s_i^3` 用因式分解 `(s₂−s₁)(s₂²+s₁s₂+s₁²)` 在 float64 下计算，减小大边长细 bin 的消去误差。

### 2.3 μ 约定

Corrfunc.theory.DDsmu 采用 ξ(s, μ) 的标准 μ 定义：点对分离矢量与视线方向（z 轴）夹角的余弦，`mu_max=1.0` 时 μ bin 覆盖 [0, 1)，南北半球的点对落入同一 bin（用户已确认）。2.1 节的 `V_bin = (4π/3)·Δμ·(s₂³−s₁³)` 按此约定成立。验收 A1/A3 的逐 bin 对比保留为实现正确性的常规核对（防止装配 bug，以及只验球壳总量、逐 bin 错 2 倍也发现不了的偷懒验证），不作为约定未知项。

## 3. 代码落点

### A. `src/LSS_python/tpcf.py`

1. 新增 `analytic_rr_box(sedges, mubin, boxsize, norm)`：返回 `(sbin, mubin)` float64 解析期望直方图。输入校验镜像 `run_tpCF` 的 periodic 分支（有限正盒长、`smax < min(box)/2`、norm > 0）。
2. 新增 `cal_tpCF_analytic_from_DD(DD_result, data, sbin, mubin, boxsize, with_weight=False, *, dd_weighted=None)`：组装第 4 节契约的结果字典。
   - 权重模式读取镜像 `cal_tpCF_from_pairs`：`dd_weighted=None` 时走 `pair_weight_mode` 元数据优先、`np.any(weightavg != 0)` 回退。
   - `sedges`/`muedges` 从 `DD_result` 的 `smin`/`smax`/`mumax`（兼容 `mu_max`）字段重建，与现行 LS 路径同一来源、同一表精度。
   - 零 bin、norm==0（N < 2）按 2.2 节处理。
3. `run_tpCF`、`run_tpCF_mock` 及本模块其余函数零改动。

### B. `src/LSS_python/tpcf_cache.py`

1. `build_measurement_metadata` 增加关键字 `estimator="landy_szalay"`，默认值保持存量调用不变；解析测量传 `"dd_rr_analytic"`。
2. 新增 `build_analytic_expected_metadata(args, sedges)`：无 random 版的期望元数据构造。`inputs` 只含 data（`inspect_npy_info` + `file_identity`）；`random_weights=None`；`box_weight_configs` 复用其 data 分支；返回 DD 的 expected pair 元数据与 expected measurement 元数据。不复用 `build_box_expected_metadata`（它强制读 random 文件）与 `plan_pair_cache`（按 DD/DR/RR 三元组设计）。
3. `build_pair_metadata`、`check_pair_cache`、`save_pair_counts`、`save_tpcf_result` 原样复用，不改。

### C. `src/LSS_python/xismu.py`

新增独立类 `xismu_analytic`，与 `xismu` 并列、不继承、互不引用；`__all__` 增补。原版 `xismu` 仅按审查确认同步增加 `self.with_weight` 属性与 `save()` 默认继承行为，其余逻辑（含 `_read_from_BINARY` 读取规则）零改动；普通 LS 文件不适用 `xismu_analytic`，由调用方改用原对象。

- `__init__(smax, sbin, mubin, DDnorm, RRnorm, S, Mu, DD, RR, sum_wd, sum_wd2, set_data=True)`：无 DR；解析路径下 `DDnorm` 与 `RRnorm` 恒同（均为 `norm_d1d2`）。`set_data=True` 时归一化行为与 `xismu.__init__` 一致。`self.with_weight` 初始为 `None`。
- `load(filename, smax=150, sbin=150, mubin=120, deal_with_0s0mu=True)`：类方法，直接读第 4 节契约字典，不经 `xismu.load`。`sbin`、`mubin`、`smax` 从文件数组与 `sedges` 恢复（调用方传参仅作占位）。存在 `measurement_metadata` 时校验 `estimator == "dd_rr_analytic"` 且 `periodic` 为真，不匹配报错；缺失元数据时若含 `DRnpairs`、`DRwpairs`、`norm_d1r2`、`norm_r1r2` 或 `DR`（普通 LS 文件特征）则拒绝，避免把 LS 结果误当解析结果。`deal_with_0s0mu` 仅清理退化零 RR bin（合法解析文件不出现）。
- `save(filename, with_weight=None)`：从对象状态重建同一契约字典，保留载入的 measurement/weight 元数据。`with_weight=None` 时继承读取记录的 `self.with_weight`（内存构造对象回退 `True`），显式布尔值覆盖。非加权 `DDnpairs` 在数值为非负精确整数时恢复为 `uint64`。沿用原版单套直方图设计，不保留双套直方图。
- `get_xis()`：ξ = (DD − RR)/RR（归一化后数组）；退化零 RR bin 置 0.0（合法文件不出现），不用 1e-15 替换后留 −1 的现行写法。
- `integrate_tpcf(...)`：参数与返回结构和 `xismu.integrate_tpcf` 对齐（`smin/smax/mumin/mumax/s_xis/intximu/with_s2/mupack/is_norm/quick_return/remove_last_one/norm_method/eta`），公式去掉 DR 项：`xis_s = (ΣDD − ΣRR)/ΣRR`、`Xis_need = (DD − RR)/RR`。复用模块级 `packarray1d`、`packarray2d`、`meannorm`、`_normalize_angular_profile`。区间边界用 `np.searchsorted` 在 bin 中心上按 `[lower, upper)` 选取；任一方向选区为空（含下限超过全部分箱中心、`upper ≤ lower` 等）立即抛 `ValueError`，不静默回退。
- 原版 `xismu` 同步改动：`__init__` 增加 `self.with_weight = None`；`_read_from_BINARY` 记录源文件 `with_weight`；`save(filename, with_weight=None)` 缺省继承已载入模式并写回 `bool(with_weight)`，显式传参保持旧行为，内存构造对象仍默认 `True`。
- 不实现 `cosmo_conv_*`、`get_specific_2d`、CUTE 读取、`average_xismus_dict_list` 接入。

### D. `bin/cal_MCF_box_analytic`（新 CLI，无扩展名、可执行位）

| 参数 | 规则 |
|---|---|
| data_filename, nthreads | 位置参数，同 cal_MCF_box |
| -smin/-smax/-sbin/-mubin | 默认值同 cal_MCF_box（0/150/150/120） |
| --boxsize | 必填，1 或 3 个有限正值；`smax < min(boxsize)/2` 强制 |
| --with_weight / --set_weight_to_one / 权重 token 组 | `add_measurement_weight_arguments` + `resolve_measurement_weights`，语义同 cal_MCF_box |
| --xyz_refine_factors | 同 cal_MCF_box |
| --tpcf_filename | 必填 |
| --dd_filename | 可选 DD pair 缓存：存在且校验通过则复用，缺失或 -force 则重算并保存 |
| -force | 重算 tpCF 与 DD；未给 --dd_filename 时新 DD 只在内存 |
| --verbose | 同现有 |

与 `cal_MCF_box` 缓存契约的显式差异（帮助文本与文档写明）：本脚本只有 DD 一种 pair 产物，故无 `--rr_filename`、`--dr_filename`、`--save_dd_dr`、`--only_run_rr`、`--force_rr`；解析 RR 由 N、权重、盒长、分箱完全决定，不落盘、无缓存。

main 流程：`sedges = np.linspace(...)` → 已有 tpcf 且非 -force 则跳过 → `build_analytic_expected_metadata` → DD 复用（`joblib.load` + `check_pair_cache`，-force 绕过）或 `run_tpCF(data, None, ..., ["DD"], ..., periodic=True, boxsize=..., pair_metadata=context)`（run_tpCF 经 `output_dict` 自行写 DD 文件）→ `prepare_box_catalog` 读 data → `cal_tpCF_analytic_from_DD` → `attach_weight_metadata` → `save_tpcf_result(..., expected_tpcf)`。无参数打印帮助并正常退出。配置日志区打印盒长、smax 校验、权重 token 与 RR 解析提示。

## 4. 存储与兼容性契约

### 最终 tpCF（joblib dict，`save_tpcf_result` 附加 `measurement_metadata`）

```python
{
    "with_weight": bool,
    "DDnpairs": (sbin, mubin) uint64,     # 自配对处理后
    "RRnpairs": (sbin, mubin) float64,     # 解析期望，可为非整数
    # with_weight=True 时追加:
    "DDwpairs": (sbin, mubin) float64,
    "RRwpairs": (sbin, mubin) float64,
    "sedges": (sbin+1,), "muedges": (mubin+1,),
    "sum_wd": float, "sum_wd2": float,    # 非加权时等于 N
    "sum_wr": None, "sum_wr2": None,      # 无 random，占位防下游 KeyError
    "norm_d1d2": float,                   # DD 与解析 RR 共用
    "tpCF": (sbin, mubin) float64,        # ξ
    # attach_weight_metadata 的 weight_* 键
    "measurement_metadata": {..., "estimator": "dd_rr_analytic",
                             "periodic": True, "boxsize": ...},
}
```

- DR 相关键一律不出现；`sum_wr*` 保留 None 占位并在文档标注语义。
- 不写 DR/RR pair 文件。

### DD pair 缓存

与现行契约完全一致：joblib 直读 structured array，`dtype.metadata` 命名空间含 `build_pair_metadata("DD", periodic=True, boxsize=..., sedges=..., mubin=..., with_weight=..., ap=None, inputs={"data": ...}, data_weights=..., random_weights=None)` 的元数据。复用校验走 `check_pair_cache`，冲突报路径、字段、缓存值、请求值与 `-force`。

## 5. 验收与交付

优先小规模内存验证与现有工具。遵守仓库 AGENTS.md：英文代码注释；不新增测试文件或框架；不运行全量回归；只跑直接相关用例。耗时或复杂验证先确认。

1. **A1 小样本精确**：N=2–10 的已知坐标 catalog，逐 (s,μ) bin 对比 Corrfunc 周期 DDsmu 直数与解析期望，核对 min-image 几何与逐 bin 装配的正确性。
2. **A2 不变量**：Σ_μ RR_analytic 等于完整球壳 norm × (4π/3)(s³ 差)/V。
3. **A3 大均匀样本**：`bin/generate_random`（立方盒，注意仅支持标量 boxsize）生成均匀 catalog，逐 bin 检验 `(DD_count − RR_analytic)/√(2 RR_analytic)` 近似标准正态（有序对两方向完全相关，方差为 2×RR×(1−p)）；非立方盒用会话内 `np.random.uniform` 内联生成同样核对。
4. **B1 均匀 data**：以均匀 catalog 为 data 跑新脚本，ξ ≈ 0（Poisson 容差内）。
5. **B2 与 LS 对照**：合成聚类样本上对比新脚本 Peebles 结果与 `cal_MCF_box` 完整 Landy–Szalay 结果，期望一致、估计量噪声不同；真实 mock 验收待用户提供路径后单独开展，不在本轮验收。
6. **B3 权重**：单位权重的加权运行与非加权结果逐 bin 一致；非单位权重小样本手工核对 `E[w_i w_j]` 与 `norm_d1d2` 的对应（含权重 2、3、4 三粒子首 bin `DD_w=12`）。
7. **B4 边界**：smin=0 自配对、极小正 `smin`（如 1e-11）不误减自配对、重复坐标零距离对、N<2 拒绝、N=2 接受、非等距 sedges、三轴非立方盒。
8. **C1 CLI**：无参帮助、缺 --boxsize、smax 越界拒绝、--dd_filename 复用/不匹配拒绝/-force 重算、已有 tpcf 跳过、verbose 日志。
9. **D1 对象**：默认继承权重模式的 save→load round-trip 逐键一致（加权与非加权、非加权 `DDnpairs` 恢复整数）；加载后 `sbin/mubin/smax` 与文件一致；`get_xis`、`integrate_tpcf`（s_xis、intximu、`mupack>1` 实际合并、`with_s2`、`norm_method` 的 None/regu/regu_hard 全部分支、`remove_last_one`）与手工分步计算一致；越界/空积分区间抛 `ValueError`；无元数据 LS 文件拒绝、estimator/periodic 元数据不匹配拒绝、退化零 RR bin 清理；原版 `xismu` 载入加权/非加权 LS 文件后 `with_weight` 正确且 `save()` 缺省继承、显式覆盖可用。
10. **E 文档**：`doc/tpcf_box_analytic.md`（英文）：公式与约定、CLI 用法、结果契约与 `xismu_analytic` 接口。交付报告列明改动、依赖、调用方式、验证结果、未验证项，及实际输入、中间文件、缓存、最终输出的绝对路径、格式与清理状态。不得触碰用户生产缓存。

执行中遇到无法从仓库确认的关键事实先询问用户。

## 6. 明确不做

- 解析版的 MPI 计算与 AP 测量已在本计划之后转为正式范围，见 `TEMP_PLAN_TPCF_ANALYTIC_MPI_AP.md`（三新入口 + 共享模块）；本计划原“不做”项中这两条不再有效。
- 仍不做：`convert_tpcf` / AP 换算管线消费解析结果、CUTE 格式。
- 现有 `xismu` 类除审查确认同步的 `self.with_weight` 属性与 `save()` 缺省继承行为外，其余行为改动与 `_read_from_BINARY` 读取规则放开。
- `smax ≥ min(L)/2` 的 wrap 修正（Ewald 类解析 RR）。
- 非周期模式与随机 catalog 估计量（已有 `cal_MCF_box` 覆盖）。
