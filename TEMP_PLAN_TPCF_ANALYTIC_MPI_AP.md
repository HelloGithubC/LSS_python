# Box 解析 RR 的 MPI 与 AP 扩展执行计划

交接执行者。仓库根目录为 `/mnt/xiaodong/xiaoliang/software/LSS_python`，下文源码路径均相对该目录。调研基线为 HEAD `f52d20b` 叠加工作区未提交的解析 RR 实现（`TEMP_PLAN_TPCF_BOX_ANALYTIC.md` 及其代码、`xismu_analytic`、审查修复均已落地，未提交）。执行前查看工作区现状，保留用户已有修改，不得覆盖或丢弃未提交工作。

本计划把 `TEMP_PLAN_TPCF_BOX_ANALYTIC.md` 第 6 节中"MPI 版本"与"AP 变换兼容"两项排除项转为正式范围，其余排除项继续有效。

## 0. 用户已确认的边界

- 全家桶三入口：`bin/cal_MCF_box_analytic_mpi`、`bin/cal_MCF_box_ap_analytic`、`bin/cal_MCF_box_ap_analytic_mpi`。
- 代码组织采用共享模块：新建 `src/LSS_python/tpcf_analytic_cli.py`（模式仿照 `tpcf_ap_cli.py` 对 `cal_MCF_box_ap` / `cal_MCF_box_ap_mpi` 的服务方式），现有串行 `bin/cal_MCF_box_analytic` 重构为薄入口，行为不变。
- 本次交付为规划文档，实施另行开始。

## 1. 已核实的基础事实

以下均为阅读现有代码确认，执行者可直接依赖，无须重新考证：

1. `src/LSS_python/tpcf_mpi.py::run_tpCF_mpi` 已支持 `run_parts=["DD"]`、`periodic=True`、`pair_metadata`、`output_dict={"DD": path}`。`pair_counting.py::build_pair_tasks` 对空块直接跳过，random 全空时仅生成 DD 任务，DD-only MPI 通路现成可用。
2. 分块约束（`_prepare_work` / `parse` 校验已实现）：周期每轴 ≥3 块、`smax ≤ min(boxsize/ngrids)`、`smax < min(boxsize)/2`。MPI 分块 DD 与串行 DD 逐 bin 精确一致（现有 `tests/test_cal_2pcf_box_mpi.py` 验证该机制），解析估计量可直接消费任一来源的 DD。
3. `src/LSS_python/tpcf_mpi_cli.py::run_measurement` 第 4 步硬编码 `cal_tpCF_from_pairs`（LS，需 DD/DR/RR 三键）；`root_control`、`prepare_cache`、集体导入与计数框架可整体复用。
4. `src/LSS_python/tpcf_cache.py::plan_pair_cache` 按三元组 DD/DR/RR 遍历，路径为 None 时也会把 DR/RR 追加进 `parts`，DD-only 场景需要跳过 DR/RR；`check_pair_cache` / `build_pair_metadata` / `build_measurement_metadata` 无需改动（`estimator` 已参数化）。
5. `src/LSS_python/AP.py::snap_box_convert_main` 返回三轴 `boxsize_new`（垂向两轴同因子、LOS 轴独立因子）。现有 AP 语义（`tpcf_ap_cli.py`）：标量原始 `--boxsize`；mark 一律在 AP 变换后的周期盒上用 wrapped 坐标重算（`--rho-fix-n/gn/r` + 必填 `--weight-power`）；配对坐标保留 AP 原数组；AP 元数据（fiducial、modify、redshift、原始与变换后盒长）进 pair 与 measurement 缓存校验；`_ap_boxsize` 可用空 catalog 在不加载 mark 的前提下解出变换后盒长。
6. 解析 RR 公式（`analytic_rr_box`，`norm × V_bin / V_box`，有序对无 1/2 因子）与估计量 `cal_tpCF_analytic_from_DD` 已实现并通过审查。AP 变换是逐轴线性缩放，把均匀分布映为均匀分布，因此解析 RR 用变换后盒长与变换后权重 norm 即为 LS-AP 路径中"Random 同步变换"的等价替换，无新数学。
7. 串行解析版的 DD 缓存元数据与 MPI 分块产出的 DD 缓存元数据同构；按既有设计（`TEMP_PLAN_MCF_BOX_PERIODIC.md`），MPI rank 数、线程数、合法 ngrids 不作为复用障碍，串行与 MPI 的 DD 缓存应当互通。
8. `xismu_analytic.load` 只校验 `estimator` 与 `periodic`，不校验 `ap`，AP/MPI 产出的最终 tpCF 文件天然可读。

## 2. 目标与范围

- 三个新入口全部执行解析估计量 `xi = DD / RR_analytic − 1`：DD 用 Corrfunc 周期计数（MPI 入口走 `run_tpCF_mpi` 分块通路），RR 由解析期望给出，无 Random catalog、无 DR。
- 周期是方法前提：所有新入口无 `--periodic` 旗标，`smax < min(effective_box)/2` 强制。普通入口 `effective_box = --boxsize`（1 或 3 值）；AP 入口 `effective_box = snap_box_convert_main` 变换后三轴盒长。
- 缓存策略沿用串行解析版：仅 `--dd_filename` 一种 pair 产物可选缓存，`--tpcf_filename` 必填，`-force` 重算；无 `--rr_filename`、`--dr_filename`、`--save_dd_dr`、`--only_run_rr`、`--force_rr`。
- AP 入口权重语义与现有 LS-AP 入口一致：`--with_weight` 必须搭配 `--rho-fix-n K` / `--rho-fix-gn K` / `--rho-fix-r R` 之一与 `--weight-power P`，mark 在变换后盒上重算；`--no-divide-by-rho` 仅限 gn。无 `--set_weight_to_one`、无 weight token 组（与 `tpcf_ap_cli.py` 保持一致）。
- 普通入口权重语义不变：weight token 组（`add_measurement_weight_arguments` + `resolve_measurement_weights`），mark 来自输入 catalog。
- MPI 入口 `--ngrids`（1 或 3 值，每轴 ≥3）必填；AP-MPI 的分块校验全部针对变换后盒长（`cal_MCF_box_ap_mpi::prepare_run` 已有同款校验可参照）。

## 3. 代码落点

### A. `src/LSS_python/tpcf_cache.py`

1. `plan_pair_cache` 增加关键字 `pair_types=PAIR_TYPES`，遍历该元组而非固定三元组；`only_run_rr` 分支不变。现有调用方全部不传该参数，行为逐位不变。
2. `build_analytic_expected_metadata` 保持现状（普通入口用）。其余函数零改动。

### B. `src/LSS_python/tpcf_mpi_cli.py`

1. `run_measurement` 增加关键字 `analytic=False`：
   - 计数段不变：仍走 `run_tpCF_mpi`，`run_parts=control["parts"] ⊆ {"DD"}`，`extra["boxsize"]` 在 `ap=True` 时取 `state["boxsize"]`（变换后盒长）的既有逻辑同时服务 AP 解析；普通解析入口 `ap=False`，用 `args.boxsize`（已规范化的三轴数组）。
   - 第 4 步：`analytic=True` 时改用 `cal_tpCF_analytic_from_DD(counts["DD"], state["data"], args.sbin, args.mubin, effective_box, args.with_weight, dd_weighted=...)`，`effective_box = state["boxsize"] if ap else args.boxsize`；`save_tpcf_result(filename, result, state.get("tpcf_metadata"))`；`ap=True` 时不调用 `attach_weight_metadata`（与 LS-AP 一致）。
   - `args.only_run_rr` / `args.rr_filename` 等解析入口不存在的属性用 `getattr(args, ..., False)` 防护，仅限 analytic 分支。
   - `mock=True` 与 `analytic=True` 互斥。
2. `root_control`、`prepare_cache` 零改动：解析入口的 `prepare_run` 自行调用 `plan_pair_cache(..., pair_types=("DD",), only_run_rr=False)` 组装 `state`，不经过 `prepare_cache`。

### C. `src/LSS_python/tpcf_analytic_cli.py`（新共享模块）

仿照 `tpcf_ap_cli.py` 的组织方式：

1. `parse_args(argv=None, *, mpi=False, ap=False)`：
   - 公共参数：`data_filename`、`nthreads` 位置参数，`-smin/-smax/-sbin/-mubin`、`--xyz_refine_factors`、`--tpcf_filename`（必填）、`--dd_filename`（可选）、`-force`、`--verbose`。
   - `ap=False`：`--boxsize`（1 或 3 个有限正值）+ `add_measurement_weight_arguments` / `resolve_measurement_weights`（沿用现串行入口）。
   - `ap=True`：`--fiducial_values` / `--modify_values`（各 2 或 3 值且等长）、`--redshift`、标量 `--boxsize`、`--rho-fix-n/-gn/-r` + `--weight-power` + `--no-divide-by-rho` 权重组（校验规则照抄 `tpcf_ap_cli.parse_args` 第 95–123 行）。
   - `mpi=True`：追加 `--ngrids`（1 或 3 个正整数）。
   - 统一校验：`smax < 0.5 × min(effective_box)`；`ap=True` 时 effective_box 由 `_ap_boxsize` 解出后再校验（`tpcf_ap_cli._ap_boxsize` 可直接复用）；`mpi=True` 时追加每轴 ≥3 与 `smax ≤ min(effective_box/ngrids)`（AP 用变换后盒长）。无参数打印帮助并正常退出。
2. `prepare_plain_catalogs(args)`：现 `bin/cal_MCF_box_analytic` 的 `read_data` + `build_analytic_expected_metadata` 流程原样迁入。
3. `prepare_ap_catalogs(args)`：镜像 `tpcf_ap_cli.prepare_ap_catalogs` 去掉 random 分支——data 经 `snap_box_convert_main` 变换、`boxsize_new` 转为 catalog dtype、mark 在 wrapped 变换后盒上按 `--rho-fix-*` 重算并施加 `--weight-power`。返回 `(data_catalog, boxsize_new)`。
4. `build_analytic_expected_metadata` 的 AP 版（模块内，如 `build_analytic_ap_expected_metadata(args, sedges)`）：inputs 仅 data；`data_weights` 用 `mark_source="recomputed_after_ap"` 的 AP 权重上下文（复用 `tpcf_ap_cli._ap_weights_context` 的 data 分支，random 置 None）；`ap` 元数据与 `tpcf_ap_cli._ap_metadata` 同构；DD 的 expected pair 元数据与 expected measurement 元数据（`estimator="dd_rr_analytic"`、`periodic=True`、`boxsize=boxsize_transformed`）。
5. `prepare_run(args)`（供 MPI 两个入口，root 上执行）：已有 tpcf 跳过 → 构建期望元数据 → `plan_pair_cache({"DD": args.dd_filename, "DR": None, "RR": None}, expected, pair_types=("DD",), force=args.force, force_rr=False, save_dd_dr=False, only_run_rr=False, verbose=args.verbose)` → 载入并（AP 时）变换 catalog → `state["boxsize"]` 存 effective_box（AP 为变换后三轴盒长）→ `state["metadata_context"]`、`state["tpcf_metadata"]`。
6. `main_plain` / `main_ap`（串行）：现 `bin/cal_MCF_box_analytic` 的 main 与 `tpcf_ap_cli.main` 的解析版流程（缓存复用 → `run_tpCF(..., ["DD"], periodic=True, boxsize=effective_box, pair_metadata=context)` → `cal_tpCF_analytic_from_DD` → 非 AP 时 `attach_weight_metadata` → `save_tpcf_result`）。
7. `print_configuration(args, nranks)`：MPI 用配置日志区，列 mode（analytic DD → tpCF）、data、ranks、threads、periodic pairs=True、mark periodic=True、original/effective box、AP 参数（AP 入口）、ngrids、block widths、s range、weight 配置、DD cache、tpcf output、force。

### D. `bin/` 入口（均为薄壳，可执行位）

| 入口 | 组合 |
|---|---|
| `cal_MCF_box_analytic`（重构） | `parse_args(mpi=False, ap=False)` + `main_plain` |
| `cal_MCF_box_analytic_mpi`（新） | `parse_args(mpi=True, ap=False)` + `run_measurement(..., analytic=True)` |
| `cal_MCF_box_ap_analytic`（新） | `parse_args(mpi=False, ap=True)` + `main_ap` |
| `cal_MCF_box_ap_analytic_mpi`（新） | `parse_args(mpi=True, ap=True)` + `run_measurement(..., analytic=True, ap=True)` |

重构后 `cal_MCF_box_analytic` 的参数集、帮助文本要点、输出文件契约与现状保持一致（验收第 1 条对照）。

## 4. 存储与兼容性契约

- **DD pair 缓存**：与现行契约完全一致（joblib structured array + `dtype.metadata` 的 `LSS_python` 命名空间）。普通解析、MPI 解析、AP 解析共享同一 DD 缓存格式；`geometry`（periodic、boxsize）、`ap`、`binning`、权重上下文参与复用校验，跨来源（串行 ↔ MPI）可互用，跨几何（普通 ↔ AP、不同宇宙学）拒绝并报字段差异。ngrids、rank 数、线程数不进校验。
- **最终 tpCF**：与串行解析版字典逐键一致（无 DR 键、`sum_wr*` 为 None、`norm_d1d2` 共用）；`measurement_metadata` 为 `estimator="dd_rr_analytic"`、`periodic=True`、`boxsize=effective_box`（AP 为变换后三轴）、AP 入口附 `ap` 元数据。`xismu_analytic` 可直接读取四类入口的全部产物，不新增校验（`ap` 仅信息性）。
- **现有 LS 入口零行为改动**：`plan_pair_cache` 与 `run_measurement` 的改动必须保持 `cal_MCF_box`、`cal_MCF_box_mpi`、`cal_MCF_box_ap`、`cal_MCF_box_ap_mpi`、mock/JK/subsample 全部现有调用行为逐位不变（验收第 9 条）。

## 5. 验收与交付

优先小规模内存验证与现有工具。遵守仓库 AGENTS.md：英文代码注释；不新增测试文件或框架；不运行全量回归；只跑直接相关用例。耗时或复杂验证（多 rank MPI 启动方式）先确认。以下为验收目标，尚未执行。

1. **串行重构回归**：重构后 `bin/cal_MCF_box_analytic` 无参帮助、参数集、结果文件契约与重构前一致；`/tmp/opencode/validate_tpcf_analytic.py` 与 `/tmp/opencode/validate_review_fixes.py` 全量重跑通过。
2. **MPI 一致性**：同一 catalog 上 `cal_MCF_box_analytic` 与 `cal_MCF_box_analytic_mpi`（≥2 rank，`--ngrids` 合法取值）的 `DDnpairs` 逐 bin 精确相等、tpCF 浮点容差内一致；串行产出的 DD 缓存给 MPI 复用、MPI 产出的给串行复用，结果不变；缓存与请求的 boxsize/sedges/权重任一不匹配时拒绝并报字段。
3. **MPI 边界**：无参帮助、缺 `--boxsize`/`--ngrids`、每轴 <3 块、`smax > min(box/ngrids)`、`smax ≥ min(box)/2` 均拒绝；已有 tpcf 跳过；`-force` 重算；空块场景（稀疏 catalog 点数少于块数）正常完成；单 rank 运行合法。
4. **AP 恒等**：`fiducial == modify` 时 AP 解析（非加权）与普通解析逐 bin 一致（变换因子为精确 1）。
5. **AP 各向异性**：均匀 catalog 经非平凡 AP 变换后 ξ ≈ 0（Poisson 容差，解析 RR 用变换后盒长）；合成聚类样本上对比 `cal_MCF_box_ap_analytic` 与 `cal_MCF_box_ap --periodic` 的 LS 结果，μ 平均曲线相关性与偏差量级达到 B2 同款标准。
6. **AP 权重**：`--with_weight` 后 mark 确为变换后盒上重算（元数据 `weights.data.mark_source == "recomputed_after_ap"`）；AP 的 DD 缓存被普通解析入口拒绝、普通解析的 DD 缓存被 AP 入口拒绝（`ap` 字段差异）；`--no-divide-by-rho` 越权使用被拒绝；变换后 `smax ≥ min(boxsize_new)/2` 与 `smax > min(boxsize_new/ngrids)`（MPI）按变换后盒长拒绝。
7. **AP-MPI 一致性**：`cal_MCF_box_ap_analytic` 与 `cal_MCF_box_ap_analytic_mpi` 结果逐 bin 一致；AP-MPI 的 DD 缓存与 AP 串行互用。
8. **对象**：`xismu_analytic.load` 对四类入口产物（含 AP 元数据与变换后 boxsize）round-trip、`get_xis`、`integrate_tpcf` 抽查一致。
9. **现有回归**：`tests/test_cal_2pcf_box_mpi.py`、`tests/test_tpcf_mpi.py`、`tests/validate_tpcf_mpi.py`、`tests/test_measurement_weights.py`、`tests/test_xismu_reorganization.py` 等直接相关用例通过；`plan_pair_cache` 与 `run_measurement` 改动对现有五类 LS 入口逐位兼容。
10. **文档与交付**：扩展 `doc/tpcf_box_analytic.md`（MPI 用法含 mpiexec 示例、AP 用法与权重语义、缓存互通规则），`doc/tpcf_mpi.md` 增补解析入口交叉引用；同步修订 `TEMP_PLAN_TPCF_BOX_ANALYTIC.md` 第 6 节排除项。交付报告列明改动、依赖、调用方式、验证结果、未验证项，及实际输入、中间文件、缓存、最终输出的绝对路径、格式与清理状态。不得触碰用户生产缓存。

执行中遇到无法从仓库确认的关键事实（如集群 MPI 启动约束）先询问用户。

## 6. 明确不做

- `convert_tpcf` / AP 换算管线消费解析结果：`xismu_analytic` 不接 `cosmo_conv_*`，AP 测量结果仅作为独立测量产出。
- 非周期解析模式、mock / Jackknife / subsample 的解析版。
- 现有 LS 入口（`cal_MCF_box*`、`cal_MCF_mock*`）与 `xismu` 类的任何行为改动。
- 真实 mock 的物理验收：待用户提供数据路径后单独开展，不在本轮。
- `smax ≥ min(L)/2` 的 wrap 修正解析 RR。
