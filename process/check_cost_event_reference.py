"""核验 DSRL 使用的冻结 Cost-event 定义与标定来源。

只读核对无阶段配置、全局幅度曲线与固定离线最大值，不生成数据或启动模型。
输入：--config 指定显式来源配置和来源 SHA。
输出：定义、单位、固定M及来源检查报告。
"""
import argparse
import json
from pathlib import Path

from process.cost_event import load_reference
from process.runtime_checks import load_settings


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    cfg=load_settings(parser.parse_args().config)
    source,_,maximum=load_reference(cfg['reference'])
    report=dict(reference=cfg['reference'],fixed_maximum=maximum,quiet_steps=8,
        step_cost='global_percentile_union_r / fixed_offline_maximum',failure_terminal_cost=1.,
        mc_weight=.5,td_control_steps=8,offline_training=False,task_sha256=source['task_sha256'],
        norm_sha256=source['norm_sha256'],semantic_stages=False,inherited_V_Q=False)
    path=Path(cfg['output']);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
