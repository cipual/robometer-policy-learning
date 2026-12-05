import numpy as np
import json
from process.evaluate_hil_adaptation import action_metrics, analyze, execution_settings


def test_human_accuracy_ignores_unmodified_steps_but_keeps_full_error_and_boundary():
    target=np.zeros((8,12)); baseline=np.ones((8,12)); prediction=np.ones((8,12))
    prediction[0]=.5; prediction[1]=20
    observed=np.ones(8,bool); observed[-1]=False
    human=np.zeros(8,bool); human[0]=True; human[-1]=True
    prediction[-1]=1000
    r=action_metrics(prediction,baseline,target,human,observed,np.ones(12),np.zeros(12))
    assert r['sse']==3 and r['baseline_sse']==12 and r['count']==12
    assert r['full_sse']==3+400*12+5*12
    assert r['full_baseline_sse'] == 7*12 and r['full_count'] == 7*12
    assert r['nonhuman_sse'] == 400*12+5*12
    assert r['nonhuman_baseline_sse'] == r['nonhuman_count'] == 6*12
    assert r['boundary_max']==.5 and r['edit_max']==19
    assert r['step_max']==19.5


def test_report_exposes_nonhuman_regression_and_excludes_zero_oracle_ties(tmp_path):
    (tmp_path/'prepared').mkdir()
    (tmp_path/'decoded').mkdir()
    cases = []
    for i in range(2):
        case = dict(case_id=str(i), episode_id='episode', oracle_accepted=True,
                    oracle_edit_rms=.1 if i else 0.)
        cases.append(case)
        baseline = np.ones((8,12))
        policy = baseline.copy()
        policy[0] = .5
        policy[1] = 2.
        np.savez(tmp_path/f'decoded/{i}.npz', predictions=np.stack([
            baseline, baseline, baseline, policy]), target=np.zeros((8,12)),
            human=np.array([True]+[False]*7), observed=np.array([True,True]+[False]*6),
            scale=np.ones(12), prefix_last=np.zeros(12))
    variants = [dict(name=n, reference_index=0) for n in
                ['ref0/gaussian','ref0/oracle','ref0/matched_random/sample0','ref0/policy/mean']]
    manifest = dict(cases=cases, variants=variants, critic_values={'policy': [[0,0,0,0],[1,0,1,1]]},
                    gradient_cosines={'policy': [1.,-1.]})
    (tmp_path/'prepared/manifest.json').write_text(json.dumps(manifest))
    report = analyze(dict(output=str(tmp_path), seed=42, bootstrap_draws=20))
    metrics = report['summary']['ref0/policy/mean']
    assert metrics['human_mse_improvement_pct'] == 75.
    assert metrics['nonhuman_action_error']['mse_improvement_pct'] == -300.
    assert metrics['full_action_error']['mse_improvement_pct'] == -112.5
    assert report['critic_diagnostics']['policy']['feasible_oracle_windows'] == 1
    assert report['critic_diagnostics']['policy']['oracle_lt_gaussian'] == 1.


def test_parallel_execution_preserves_cached_semantics_and_partitions_all_cases(tmp_path):
    import pytest
    from process.runtime_checks import sha256
    reference = tmp_path/'evaluation.json'
    source = tmp_path/'model'
    source.write_bytes(b'fixed model')
    semantic = dict(format='dsrl_hil_adaptation_evaluation_v1', physical_gpus=[0,1],
                    inputs_sha256={str(source): sha256(source)}, seed=1042, denoise_steps=10)
    reference.write_text(json.dumps(semantic))
    cfg = dict(format='dsrl_hil_adaptation_decode_execution_v1',
               evaluation_config=dict(path=str(reference), sha256=sha256(reference)),
               inputs_sha256=semantic['inputs_sha256'].copy(),
               workers=[dict(physical_gpu=i%2, cpu_cpus=[i], torch_threads=1) for i in range(6)])
    restored, workers = execution_settings(cfg)
    assert restored == semantic
    slices = [set(range(i,1922,len(workers))) for i in range(len(workers))]
    assert set.union(*slices) == set(range(1922))
    assert sum(map(len,slices)) == 1922
    cfg['inputs_sha256'][str(source)] = 'changed'
    with pytest.raises(ValueError, match='preserve the bound evaluation input'):
        execution_settings(cfg)
    cfg['inputs_sha256'] = semantic['inputs_sha256'].copy()
    cfg['workers'][1]['cpu_cpus'] = [0]
    with pytest.raises(ValueError, match='disjoint worker CPUs'):
        execution_settings(cfg)
