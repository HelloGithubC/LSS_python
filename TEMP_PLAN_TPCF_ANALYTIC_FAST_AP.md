# 解析族快速 AP 换算（tpcf_convert_main）执行计划

交接执行者。仓库根目录为 `/mnt/xiaodong/xiaoliang/software/LSS_python`，下文源码路径均相对该目录。调研基线为 HEAD `8d5ea0b` 叠加工作区未提交的解析族串行/MPI/AP 实测实现（`TEMP_PLAN_TPCF_ANALYTIC_MPI_AP.md` 及其代码已落地，未提交）。执行前查看工作区现状，保留用户已有修改。

本计划把 `TEMP_PLAN_TPCF_BOX_ANALYTIC.md` 第 6 节遗留的"`convert_tpcf` / AP 换算管线接入"转为正式范围，仅限解析族自身的换算函数与新入口，不改现有 LS 管线。

## 0. 用户已确认的边界

- **估计量语义（方案 B，精确 RR）**：只把 DD 经面积/插值映射到目标网格，分母 RR 在目标网格上闭式计算，`ξ' = M[DD] / RR'_exact − 1`。目标盒 `L_B = L_A × (α_perp, α_perp, α_parallel)`。fast-AP 因此严格成为"在目标宇宙学重测一次（`cal_MCF_box_ap_analytic`）"的近似，不镜像 LS 把 RR 当数据映射的方案。
- **路线范围**：dense 与 simple 两条都做，对齐现有 `tpcf_convert_main` / `convert_tpcf` 的能力分工。
- **CLI 形态**：新建 `bin/convert_tpcf_analytic`，不改动现有 `bin/convert_tpcf`。
- 本次交付为规划文档，实施另行开始。

## 1. 已核实的基础事实

以下均为阅读现有代码确认，执行者可直接依赖：

1. `src/LSS_python/AP.py::tpcf_convert_main` 两条路线都硬性要求 `DD/DR/RR` 三通道：dense 走 `_ap_dense.validate_xismu`（第 106–111 行逐通道校验）与 `convert_xismu`（`np.stack([DD, DR, RR])` 后面积映射，按 assistant 的 S/Mu 重建 `xismu`，norm 沿用源）；simple 走 `xismu.cosmo_conv_simple`（第 595–605 行堆三通道后在源网格上插值，网格不变）。解析对象无 DR，两条路线均需旁路。
2. **映射方向**：`_AP_core.smu_cosmo_convert(s_f, mu_f, DA_f, DA_t, H_f, H_t)` 把 fiducial frame 的 (s,μ) 坐标映到 target frame，`α_perp = DA_t/DA_f`、`α_parallel = H_f/H_t`；`convert_tpcf` 的语义为 source 在 fiducial 框架测一次，向 N 个 wrong 宇宙学批量映射。该因子约定与 `snap_box_convert_main` 的 fid→modify 逐轴缩放 `convert_array = [perp, perp, parallel]` 完全一致，因此源盒到目标盒的缩放可闭式导出：`L_B = L_A × (α_perp, α_perp, α_parallel)`。
3. **映射核通道维度泛化**：`_ap_polygon.map_counts` 对第三维做通用循环（`for c in range(channels)`，输出 `(..., channels)`），单通道 DD 映射在 Python/Numba 路线可行；`CPP/AP.py::mapping_smudata_dense_cpp` 的通道约束需实施时实测核定（验收 A6），必要时回退 `c_api=False`。simple 路线的 `mapping_smudata_to_another_cosmology_simple` 现以 ≥3 通道堆栈使用，通道处理同样实测核定。
4. `xismu_analytic` 携带换算所需的全部输入：`DD`/`RR`（load 后为归一化数组）、`DDnorm == RRnorm == norm_d1d2`、`smax`/`sbin`/`mubin`/`sedges`/`muedges`、`with_weight`、`sum_wd`/`sum_wd2`、`measurement_metadata`（含三轴 `boxsize`、`estimator="dd_rr_analytic"`、`periodic=True`、`ap`）。
5. `tpcf.analytic_rr_box(sedges, mubin, boxsize, norm)` 支持任意严格递增、非负 sedges 与均匀 μ 分箱（`Δμ = 1/mubin`），返回精确期望 `norm × V_bin / V_box`；约束 `smax < min(boxsize)/2`。所有现有解析入口产出的 μ 边界均为均匀 [0,1]。
6. `ap_geometry(redshift, fid..., modify...)` 返回 `alpha_perp`、`alpha_parallel`（z=0 时按 fixed-H0 模型两者精确为 1）；`validate_mapping` 的映射窗口 `(smin_mapping, smax_mapping, 0, 1)` 语义与 LS 路线完全一致，解析版原样继承。
7. `bin/convert_tpcf` 的分工约定（实施时更正）：`len(fiducial_params)==2` 与 `==3` 两个分支都传 `assis_xismu=ass_xismu`，恒走 dense 路线（`convert_method` 默认 `dense`）；2/3 参数只决定是否传入 `wa_f`/`wa_m`。simple 路线仅由函数 API 的 `convert_method="simple"` 使用；其核 `mapping_smudata_to_another_cosmology_simple` 假设单位宽 s 分箱（`sedges == arange(sbin+1)`）。source/assistant 经 `xismu.load` 加载（source 硬编码 750×600）；MPI scatter/gather 按 rank 切分 N 个 wrong 宇宙学；输出为 xismu 对象的 plain list；`smax-mapping` 上限 150。
8. dense 映射核 `_ap_polygon.map_counts` 按均匀网格计算源/目标单元边界（`source_ds = smax/ns`、`target_ds = smax/nt_s`、`dmu = 1/nm`），因此解析 dense 路径必须校验源与 assistant 的 `sedges` 均匀覆盖 [0, smax]、`muedges` 均匀覆盖 [0,1]；`xismu_analytic` 支持非均匀 sedges，但进入换算前须拒绝。

## 2. 目标与范围

- 新增 `AP.py::tpcf_convert_main_analytic(source, omega_mf, w_f, omega_mm, w_m, redshift, convert_method, assis_xismu, wa_f, wa_m, smin_mapping, smax_mapping, c_api, convert_algorithm) -> xismu_analytic`，签名镜像 `tpcf_convert_main`；dense 与 simple 双路线。
- 新增 `bin/convert_tpcf_analytic`，CLI 镜像 `bin/convert_tpcf`（位置参数、`--redshift`、`--smax-mapping`、`-v`、`--message-filename`，MPI 并行，plain list 输出），但 source/assistant 用 `xismu_analytic.load`、形状从文件自恢复、不硬编码 750×600。
- 输出对象为 `xismu_analytic`：无 DR，`sum_wr*` 为 None，`with_weight` 与 norm 继承源，`measurement_metadata` 更新为目标 frame（`boxsize = L_B` 三轴元组、`ap` 记录 fid/modify/redshift/源盒/目标盒）。转换逻辑放 `AP.py` 与 `_ap_dense.py`，**不给 `xismu_analytic` 类加 `cosmo_conv_*` 方法**，维持前轮"对象只做数据容器"的边界。
- 现有 LS 管线零改动：`tpcf_convert_main`、`convert_xismu`、`validate_xismu`、`cosmo_conv_simple`、`bin/convert_tpcf`、映射核一律不动，只做增量旁路。

### 范围限制

- **source 必须为非 AP 测量**（`measurement_metadata.ap is None` 且 `boxsize` 为有限正三轴）：fast-AP 的工作流是"fiducial 框架测一次 → 批量换算到各 wrong frame"，AP 测量源的变换复合不在本轮；违反即拒绝并报字段。
- source 必须 `estimator == "dd_rr_analytic"`、`periodic is True`（`xismu_analytic.load` 已强制）；目标 μ 边界必须均匀 [0,1]（`analytic_rr_box` 的前提），不满足拒绝。
- dense 目标网格由 assistant 提供，`smax` 与源严格一致（沿用 `validate_xismu` 的 1e-12 规则）；assistant=None 不支持（与现有 CLI 对称）。
- 网格前提：dense 要求源与 assistant 的 sedges 均匀覆盖 [0, smax]、muedges 均匀覆盖 [0,1]；simple 额外要求源 sedges 为单位宽整数分箱（`0,1,…,sbin`，`smax == sbin`），且逆映射坐标留在源网格内（`s1 < sbin - 1`、`mu1_scaled < mubin`，旧核无边界检查，越界即拒绝）。不满足一律拒绝并报字段。
- 转换后需复核 `smax < min(L_B)/2`：AP 因子可能压短某轴，源合法不代表目标合法，越界拒绝。
- survey/mock（无盒）场景不适用：解析估计量仅周期盒有效，`convert_tpcf` 的无盒用法保持原样。

## 3. 数学定义

对源测量（fiducial 框架，盒 `L_A`，归一化计数 `DD`，norm `= norm_d1d2`）与目标宇宙学（`ap_geometry` 给出 `α_perp, α_parallel`）：

```
L_B        = L_A × (α_perp, α_perp, α_parallel)        # 与 snap_box_convert_main 的 convert_array 同
DD'        = M[DD]                                      # 面积映射（dense）或源网格插值（simple），线性算子
RR'_exact  = analytic_rr_box(sedges_target, mubin_target, L_B, norm)
ξ'         = DD'_raw / RR'_exact − 1,   DD'_raw = DD' × norm
```

- dense：`sedges_target`/`mubin_target` 取自 assistant 的 `sedges`/`mubin`（可非均匀 s 边界，但校验须均匀）；simple：目标网格即源网格，`sedges_target = 源 sedges`。
- simple 插值对象为无量纲场 `1 + ξ = DD / RR_exact(source grid)`（源盒闭式 RR），插值后乘回目标网格精确 RR 重建 DD；禁止直接插值带 bin 体积因子的原始计数（否则 `1+ξ` 会乘上 `(s1/s2)^2 · V_B/V_A` 的雅可比偏差，LS 路线因三通道同插值才抵消）。
- 加权源：`DD` 为 `DDwpairs`、norm 为加权 norm，同一公式成立；转换继承源的 `with_weight` 通道与 norm，不重新估计 mark。
- 零/空 bin 约定沿用解析族：RR'_exact > 0 对一切正宽度 bin 成立，`RR == 0` 的退化 bin 置 ξ' = 0（合法输入不出现，防御性处理）。
- 映射窗口 `(smin_mapping, smax_mapping)` 内外行为与 LS 路线一致（窗口外目标 bin 不映射，保持零）；解析版不引入新的窗口语义。
- 恒等极限：`modify == fiducial` 或 z=0 时 `α = 1`、`L_B = L_A`，dense 在同网格下逐 bin 还原源结果，simple 亦然——验收 A1/A2 据此立标准。

## 4. 代码落点

### A. `src/LSS_python/_ap_dense.py`（增量）

1. `validate_xismu_analytic(source, assistant=None)`：镜像 `validate_xismu` 的网格/smax 规则，但只校验 `DD`、`RR` 与共同 norm；追加源元数据校验（`estimator`、`periodic`、`ap is None`、`boxsize` 三轴有限正）；assistant 存在时校验其 `sedges`/`muedges`（μ 均匀 [0,1] 容差内）与 smax 一致。
2. `convert_xismu_analytic(source, geometry, sbin2, mubin2, smin_mapping, smax_mapping, assistant, c_api, convert_algorithm)`：单通道映射 `source.DD[:, :, np.newaxis]` → `DD'`；`RR'_exact = analytic_rr_box(...)`；构造 `xismu_analytic`（lazy import `xismu`/`analytic_rr_box`，沿用 `convert_xismu` 的延迟导入模式）；S/Mu 取 assistant；`measurement_metadata` 更新（目标盒、ap 元数据含 `boxsize_original = tuple(L_A)`、`boxsize_transformed = tuple(L_B)`，字段名沿用 `_ap_metadata` 同名键）；复核 `smax < min(L_B)/2`。

### B. `src/LSS_python/AP.py`（增量）

1. `tpcf_convert_main_analytic(...)`：镜像 `tpcf_convert_main` 的签名与分支——dense 分支要求 assistant 并走 `convert_xismu_analytic`；simple 分支在源网格上构造无量纲场 `DD/RR_exact(源盒)` 后以单通道堆栈调 `mapping_smudata_to_another_cosmology_simple`，网格不变，再乘回同网格目标盒闭式 RR 重建 DD。复用 `validate_algorithm`、`ap_geometry`、`normalize_background_inputs`。
2. `tpcf_convert_main` 零改动。

### C. `bin/convert_tpcf_analytic`（新 CLI，可执行位）

镜像 `bin/convert_tpcf`：位置参数 `xismu_source_filename`、`xismu_ass_filename`、`wrong_params`（N×2 或 N×3 .npy）、`fiducial_params`（2 或 3 值）、`out_filename`；`--redshift` 必填、`--smax-mapping` 默认 60（上限 150）、`-v`、`--message-filename`。分支与现有 CLI 一致：两个分支都传 assistant 恒走 dense，2/3 参数只决定是否传 `wa_f`/`wa_m`（simple 路线在函数 API 提供，CLI 不暴露 `convert_method`）。source/assistant 用 `xismu_analytic.load`（形状自恢复）；MPI scatter/gather 逻辑照抄；错误信息带宇宙学点与 `original_error` 的包装模式照抄（解析 CLI 同时捕获 `RuntimeError` 与 `ValueError`）。无参数打印帮助并正常退出。运行方式与现有相同（`mpiexec -n R python bin/convert_tpcf_analytic ...`）。

### D. 文档

`doc/tpcf_box_analytic.md` 新增 "Fast AP conversion" 章节：公式与方案 B 语义、与正向 `cal_MCF_box_ap_analytic` 的关系、CLI 用法（含 mpiexec 示例）、源限制（非 AP 测量、周期盒）、转换产物契约。必要时交叉引用 `doc/tpCF_AP_note.md`（按其实施时现状决定）。

## 5. 验收与交付

优先小规模内存验证与现有工具。遵守仓库 AGENTS.md：英文代码注释；不新增测试文件或框架；不运行全量回归；只跑直接相关用例。以下为验收目标，尚未执行。

1. **A1 恒等（参数）**：`modify == fiducial` 时 dense（同网格 assistant）与 simple 的转换结果逐 bin 还原源 `DDnpairs`/`tpCF`；z=0 同样恒等。
2. **A2 恒等（几何）**：dense 下目标网格 == 源网格时，映射对角占优、总量守恒（`ΣDD' == ΣDD` 容差内）。
3. **A3 正向对照（核心）**：合成聚类样本先以 `cal_MCF_box_analytic` 在 fiducial 框架细网格测一次，fast-AP 换算到某 wrong 宇宙学，与 `cal_MCF_box_ap_analytic` 对同一 wrong 宇宙学的直接测量对比（比较映射窗口内、`smax` 边缘截断以外的内部 bin）：dense 与 simple 均要求 μ 平均曲线相关性 > 0.99、最大偏差相对信号 < 15%；simple 额外回归检验平滑大尺度区无 `(s1/s2)^2·V_B/V_A` 体积/雅可比偏差（`|1+ξ−1|` 在统计噪声内）。simple 同款对照在源网格 = 目标网格下进行。
4. **A4 LS 回归**：`convert_tpcf` / `tpcf_convert_main` 现有行为逐位不变；`tests/test_ap_polygon.py`、`tests/validate_ap_curved.py`、`tests/validate_ap_migration.py` 等直接相关测试通过。
5. **A5 边界**：AP 测量源（`ap` 非 None）拒绝、缺 `boxsize` 元数据拒绝、目标 μ 非均匀拒绝、`smax ≥ min(L_B)/2`（构造压短轴的宇宙学）拒绝、`convert_algorithm` 非法值拒绝、2/3 参数分支与 wa 传参正确。
6. **A6 映射核**：单通道 DD 映射在 `c_api=True`（C++）与 `c_api=False`（Numba）下结果一致；与三通道打包 `[DD, RR, dummy]` 映射后取 DD 通道逐 bin 一致（核证通道泛化）；simple 路线通道处理同样实测。
7. **A7 对象与 CLI**：转换产物 `xismu_analytic` round-trip、`get_xis`、`integrate_tpcf` 抽查一致，`measurement_metadata.boxsize` 为目标盒、`ap` 字段完整；`bin/convert_tpcf_analytic` 无参帮助、wrong_params 形状校验、`--message-filename`、MPI 2 rank 与单进程逐点一致、输出 list 长度与顺序保持。
8. **A8 加权**：加权源（`--with_weight` 产物）转换后 `DDwpairs`/`RRwpairs` 语义正确，`with_weight` 继承，非加权源转换不产生加权键。
9. **文档与交付报告**：公式、用法、限制、产物契约齐备；报告列明改动、依赖、调用方式、验证结果、未验证项，及实际输入、中间文件、输出的绝对路径、格式与清理状态。不得触碰用户生产缓存。

执行中遇到无法从仓库确认的关键事实（尤其 C++ 核与 simple 核的通道约束）先实测核定，仍不明确则询问用户。

## 6. 明确不做

- 现有 LS 换算管线（`tpcf_convert_main`、`convert_xismu`、`cosmo_conv_simple`、`bin/convert_tpcf`、映射核）的任何行为改动。
- `xismu_analytic` 类上添加 `cosmo_conv_*` 方法；对象保持纯数据容器。
- AP 测量源的复合换算（source 自带非 None `ap` 时拒绝）；survey/mock 无盒场景的解析换算。
- 方案 A（RR 过映射）及任何把解析 RR 当数据重分箱的路径。
- `assistant=None` 的合成目标网格；对现有 `convert_tpcf` CLI 的兼容改造。
