# specforge_glm_port —— GLM 对 SpecForge@c021844 的移植 overlay(Dockerfile.4 的唯一内部件)

## 这是什么

`rb2` 冒烟验证过的训练栈里,SpecForge 部分 = **公开基座 commit c021844** + **站内未提交的 GLM 移植改动**。
本目录把后者从 .55 的 cephfs 工作树(`HEAD=c021844`,工作区干净)原样导出,共 20 KB 左右:

| 文件 | 大小 | md5 | 内容 |
|---|---|---|---|
| `specforge_glm_port_c021844.patch` | 9 166 B | `f5e8e66aa61fe422725aacb30e84946b` | `git diff` 输出:8 个已有文件的改动(builtin 注册 dmtp2、dflash_family 的 `min_supervised_position`、dmtp/data 版本校验、providers、model_providers、draft `__init__`、feature_store、training/assembly) |
| `specforge_glm_port_newfiles_c021844.tar.gz` | 6 943 B | `7839001516e7319d5dfb583d09db36be` | 5 个新增源文件:`specforge/algorithms/dmtp/{dmtp2,data_dmtp2,providers2}.py`、`specforge/modeling/draft/{dmtp2_residual,dmtp_residual}.py`(rund 草稿架构 DFlash2T1ResidualDraftModel 即在此) |
| `validate_dmtp_residual_port.py` | 2 910 B | `babdc8d32c9a3d186729f4fa9fcb4e5b` | 移植验证脚本(原始位置 `tools/`,构建后放回 `tools/` 供手动复跑,非门禁) |

导出时间 2026-12-05;导出与钉版过程见 09_冒烟复现_20261204 回执及 README(冒烟档)。

## 在 Dockerfile.4 里的用法

```dockerfile
RUN git clone https://github.com/calyoung80/SpecForge.git /workspace/SpecForge \
    && cd /workspace/SpecForge && git checkout c02184448f9b000060df50307b7044c3b475ad79
COPY specforge_glm_port/ /tmp/glm_port/
RUN cd /workspace/SpecForge \
    && git apply /tmp/glm_port/specforge_glm_port_c021844.patch \
    && tar xzf /tmp/glm_port/specforge_glm_port_newfiles_c021844.tar.gz \
    && cp /tmp/glm_port/validate_dmtp_residual_port.py tools/
```

tar 包内路径即 SpecForge 根相对路径,在仓库根解包即落位;patch 是对干净 c021844 检出的
`git diff`,`git apply --check` 应通过(不过即表示基座漂移,先停下核对)。

## 何时可以删掉这个目录(目标态)

这是外网构建链上**唯一**的站内私有件。团队把这 14 个文件的改动(8 改 + 5 新 + tools 脚本)
提交并推送到 `calyoung80/SpecForge` 的一个分支(例如 `dmtp-glm`)后:

1. Dockerfile.4 里把 `SPECFORGE_REF` 从 `c021844…` 换成该分支/commit;
2. 删掉 `COPY specforge_glm_port/` 与 `git apply`/`tar` 两个 RUN 段;
3. 删除本目录。

届时 Dockerfile.4 达成 100% 公开源构建。注意:calyoung80/SpecForge 的对象库**已含**
c021844("support DMTP",2026-11-02,作者 jiapingW/canghua),推分支时直接从它切出去即可,
无需从 sgl-project 上游搬对象。
