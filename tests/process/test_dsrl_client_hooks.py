"""Run in the embedded EVA environment; no ROS participant or publisher is created."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from core.app.handlers import control, recording
from core.config import ConfigDict
from core.recorder.episode import EpisodeLogger
from core.types import Observation
from robots.base import ActuatorGroup, ObservationSchema, Robot


def test_cost_feedback_uses_kernel_raw_request_and_waits_for_publication_ack():
    from process.dsrl_client import DSRLPolicyClient
    from policy_client.base import PolicyRequestError
    calls=[]
    client=SimpleNamespace(metadata={'cost_event_feedback':True},_pending_cost_feedback=None,
        episode_id='episode',_chunk_id='chunk',_row=0,
        _request=lambda message:calls.append(message) or dict(stop_requested=False))
    source={'_residual_capture_time':1.}
    import pytest
    with pytest.raises(PolicyRequestError,match='Missing measured'):
        DSRLPolicyClient.record_execution(client,np.zeros(14),source)
    assert not calls and client._row==0
    raw=np.zeros((1,14),np.float32);raw[0,0]=.2
    DSRLPolicyClient.prepare_cost_feedback(client,np.zeros(14),dict(human_delta_raw=raw,human_active=[True]))
    def fail(message):raise PolicyRequestError('unconfirmed publication')
    client._request=fail
    with pytest.raises(PolicyRequestError):DSRLPolicyClient.record_execution(client,raw[0],source)
    assert client._pending_cost_feedback is not None and client._row==0
    client._request=lambda message:calls.append(message) or dict(stop_requested=False)
    DSRLPolicyClient.record_execution(client,raw[0],source)
    assert calls[0]['cost_feedback']['human_delta_raw'][0]==pytest.approx(.2)
    assert client._pending_cost_feedback is None and client._row==1


def test_publication_ack_is_after_transport_and_uses_the_same_source(monkeypatch):
    calls = []
    source = dict(state=np.zeros(2, np.float32), _residual_capture_time=10.)
    policy = SimpleNamespace(requires_execution_feedback=True, stop_requested=False,
                             record_execution=lambda action, obs: calls.append(('ack', obs)))
    transport = SimpleNamespace(has_sim_publishers=lambda: False,
                                publish_action=lambda action, target: calls.append(('publish', target)))
    runtime = SimpleNamespace(policy=policy, transport=transport)
    monkeypatch.setattr(control, 'record_executed_action',
                        lambda *args, **kwargs: calls.append(('record', kwargs['source_observation'])))
    control.publish_real_action_with_preview(ConfigDict({}), runtime, np.zeros(2),
                                             SimpleNamespace(step_index=0), source_observation=source)
    assert [row[0] for row in calls] == ['publish', 'record', 'ack']
    assert calls[-1][1] is source


def test_episode_lifecycle_link_survives_native_save_and_readonly_clip_lookup(tmp_path, monkeypatch):
    robot = Robot(name='feedback_fixture', actuator_groups=(ActuatorGroup('arm', 2, ('a', 'b')),),
                  initial_qpos=np.zeros(2, np.float32),
                  observation_schema=ObservationSchema(cameras=(), state_composition=('arm',)))
    logger = EpisodeLogger(tmp_path, robot, fps=15, eval_mode=True,
                           dataset_keys=ConfigDict(state_key='state', eef_key='eef',
                                                    action_key='action', video_keys={}))
    calls = []
    policy = SimpleNamespace(requires_execution_feedback=True,
        begin_episode=lambda task, index: dict(policy_episode_id='fixture-episode'),
        end_episode=lambda: calls.append('end'))
    runtime = SimpleNamespace(episode_logger=logger, policy=policy,
                              transport=SimpleNamespace(start_policy_collection=lambda: None))
    for function in ('prepare_collection_capture', 'stop_collection_capture',
                     'suspend_evaluation_gc', 'resume_evaluation_gc'):
        monkeypatch.setattr(recording, function, lambda *args: None)
    recording.start_episode(runtime, SimpleNamespace(selected_task='test'))
    logger.set_episode_meta(clip_id='fixture-clip', score=3, max_score=3)
    for index in range(2):
        logger.record_step(Observation(images={}, state_qpos=np.zeros(2, np.float32)),
                           np.zeros(2, np.float32), timestamp=10 + index / 15)
    recording.end_episode(runtime)
    logger.wait_for_saves()
    path = tmp_path / 'meta/episodes.jsonl'
    before = path.read_bytes()
    rows = [json.loads(line) for line in before.decode().splitlines()]
    assert rows[0]['policy_episode_id'] == 'fixture-episode'
    assert logger.episode_index_for_clip_id('fixture-clip') == 0
    assert path.read_bytes() == before
    assert calls == ['end']
    logger.finalize()


def test_training_config_rejects_stale_eval_start_requests():
    from core.app.console.server import ConsoleRequestHandler
    replies, queued = [], []
    handler = SimpleNamespace(ctx=SimpleNamespace(config=SimpleNamespace(eval=None)),
                              _send_json=lambda status, body: replies.append((status, body)),
                              _enqueue=queued.append)
    ConsoleRequestHandler._eval_start(handler, dict(clip_id='old-iql',prompt='test',trial=1))
    assert replies[0][0] == 409 and not queued


def test_feedback_failure_stops_control_without_exiting_client(monkeypatch):
    from core.app.handlers import io
    from core.app.state import SessionMode, SessionStatus
    from policy_client.base import PolicyRequestError
    calls=[]
    def failed(obs):
        raise PolicyRequestError('source gap')
    runtime=SimpleNamespace(infer_strategy=None,policy=SimpleNamespace(
        requires_execution_feedback=True,observe=failed))
    session=SimpleNamespace(mode=SessionMode.REAL,selected_task='test',last_error='')
    monkeypatch.setattr(control,'is_replay',lambda runtime:False)
    monkeypatch.setattr(io,'_loop_observation',lambda *args:dict(state=np.zeros(14)))
    monkeypatch.setattr(control,'stop_collection_capture',lambda runtime:calls.append('stop'))
    monkeypatch.setattr(control,'mark_rollout_save_ready',lambda *args:calls.append('retain'))
    monkeypatch.setattr(control,'set_status',lambda session,status,**kw:setattr(session,'status',status))
    assert control.publish_next_action(ConfigDict({}),runtime,session) is False
    assert calls==['stop','retain'] and session.status is SessionStatus.READY


def test_rtc_fault_aborts_learning_but_leaves_native_recording_saveable():
    from process.dsrl_client import DSRLPolicyClient
    calls=[]
    client=object.__new__(DSRLPolicyClient)
    client.episode_id='faulted-fixture'
    client.execution_error='prefetch missed committed prefix'
    client.execution=SimpleNamespace(reset=lambda:calls.append('reset'))
    client._request=lambda message:calls.append(message)
    client.end_episode()
    assert calls[0]['kind']=='abort' and calls[0]['episode_id']=='faulted-fixture'
    assert calls[1]=='reset' and client.episode_id is None


def test_native_return_discards_backend_and_cancels_recording_without_save(monkeypatch):
    calls=[]
    runtime=SimpleNamespace(
        policy=SimpleNamespace(discard_episode=lambda:calls.append('discard_rpc')),
        rollout_episode_logger=SimpleNamespace(has_active_episode=True,
            cancel_episode=lambda reason:calls.append('cancel_native')),
        transport=SimpleNamespace(stop_collection=lambda:calls.append('stop_transport')))
    monkeypatch.setattr(recording,'stop_collection_capture',lambda runtime:calls.append('stop_capture'))
    recording.discard_rollout_episode(runtime)
    assert calls==['stop_capture','discard_rpc','cancel_native','stop_transport']
    assert not runtime.rollout_save_ready and not runtime.rollout_policy_actions


def test_closed_dsrl_recording_cannot_restart_capture_or_clear_save_ready(monkeypatch):
    import core.app.run as app
    from core.app.state import SessionMode, SessionStatus
    from process.dsrl_client import DSRLPolicyClient
    client=object.__new__(DSRLPolicyClient)
    client.episode_id=None
    client.execution_error='Discontinuous DSRL source observations'
    runtime=SimpleNamespace(web_phase='idle',policy=client,rollout_intervention_active=False,
                            rollout_save_ready=True,rollout_save_reason='residual alignment error')
    session=SimpleNamespace(mode=SessionMode.REAL,status=SessionStatus.READY,
                            is_setup_done=True,step_index=698,last_error='')
    def forbidden(*args,**kwargs):
        raise AssertionError('closed trajectory restarted or changed its raw recording')
    for name in ('run_warmup_and_start','start_collection_capture','start_inference_loop'):
        monkeypatch.setattr(app,name,forbidden)
    app._handle_web_command('web:run',ConfigDict({}),runtime,session)
    assert 'cannot resume' in session.last_error and 'press B' in session.last_error
    assert 'Discontinuous' in session.last_error
    assert session.status is SessionStatus.READY and session.step_index==698
    assert runtime.rollout_save_ready and runtime.rollout_save_reason=='residual alignment error'


def test_dsrl_freeze_preserves_original_fault_and_active_episode_resume_is_valid():
    from process.dsrl_client import DSRLPolicyClient
    from policy_client.base import PolicyRequestError
    client=object.__new__(DSRLPolicyClient)
    client.episode_id='still-active';client.execution_error=None
    assert client.validate_episode_resume() is None
    client.execution_error='original source gap'
    client.execution=SimpleNamespace(reset=lambda:None)
    client.freeze_execution()
    assert client.execution_error=='original source gap'
    with pytest.raises(PolicyRequestError,match='original source gap'):
        client.validate_episode_resume()


def test_dsrl_reuses_dense_source_recovery_without_closing_recording():
    from process.dsrl_strategy import DSRLRTCStrategy
    from policy_client._dense_execution import DenseExecution
    calls=[]
    client=SimpleNamespace(clock_id='same-episode:0',fatal_error=None)
    driver=DenseExecution(lambda frame,prefix:dict(actions=np.zeros((8,14),np.float32)),
                         lambda frame,history,bundle,**kw:bundle)
    client.execution=driver
    client.prepare_initial=lambda obs:driver.prepare_initial(obs,obs['_residual_capture_time'])
    client.observe=lambda obs:driver.observe(obs,obs['_residual_capture_time'])
    client.published_action=driver.published
    def censor(reason,wait=False):calls.append(reason);driver.censor(reason)
    client.censor_execution=censor
    strategy=DSRLRTCStrategy();strategy.bind_source_rtc(client);strategy.start_loop('test',None,None)
    def obs(t):return dict(_residual_capture_time=t,state=np.zeros(14))
    try:
        assert not strategy.control_observation(obs(1.),'real')
        assert strategy.control_observation(obs(1.067),'real')
        action=strategy.pop_next_action();strategy.published_action(action)
        assert not strategy.control_observation(obs(2.),'real')
        assert len(calls)==1 and strategy.running
        assert not strategy.control_observation(obs(2.),'real')  # Prepared frame is not republished.
        assert strategy.control_observation(obs(2.067),'real')
        action=strategy.pop_next_action();strategy.published_action(action)
        assert driver.step==1 and strategy._source_wait is None and strategy.running
        assert client.clock_id=='same-episode:0' and not client.fatal_error
    finally:driver.close()
