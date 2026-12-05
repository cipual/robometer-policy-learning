"""Noise-decision clock, factual execution, manual labels and exact resume; no ROS."""
import json,time,threading
from pathlib import Path
import numpy as np
import pytest
import torch
from process.online_dsrl import OnlineDSRL,materialize

class Frozen:
    def __init__(self):
        self.contexts={}
        self.entered=threading.Event();self.release=None
    def features(self,obs,*,prefix=None):
        obs=materialize(obs);p=np.zeros(71,np.float32)
        if prefix is not None and len(prefix):p[:70]=np.asarray(prefix).reshape(-1);p[-1]=1
        return dict(state=obs['state'],vlm_features=np.zeros(16,np.float32),rtc_prefix=p)
    def prepare(self,obs,*,prefix=None):
        self.entered.set()
        if self.release is not None:assert self.release.wait(3)
        token=str(len(self.contexts));self.contexts[token]=(materialize(obs),len(prefix) if prefix is not None else 0)
        return self.features(obs,prefix=prefix),token
    def infer(self,obs,*,noise,baseline_noise):
        obs,delay=self.contexts.pop(obs['dsrl_context_id'])
        assert noise.shape==baseline_noise.shape==(50,32)
        def actions(value):
            a=obs['state'][None]+value[delay:delay+8,:14]*.01;a[:,[6,13]]=100;return a
        return dict(actions=actions(noise),baseline_actions=actions(baseline_noise))

class Reward:
    def predict(self,frames,indices,task,episode_id):
        return np.full(len(indices),.25,np.float32),np.zeros(len(indices),np.float32)

def observation(step):
    t=100+step/15;s=np.zeros(14,np.float32);s[[6,13]]=100
    return dict(state=s,images={k:np.full((8,8,3),step,np.uint8) for k in ('cam_high','cam_left_wrist','cam_right_wrist')},prompt='test',_residual_capture_time=t,_image_source_times={k:t for k in ('cam_high','cam_left_wrist','cam_right_wrist')})

def settings(path):
    learner=dict(features=dict(state=14,vlm_features=16,rtc_prefix=71),capacity=16,noise_bound=2.,noise_dim=32,chunk_size=8,model_horizon=50,warmup_seed=42,success_threshold=None,step_penalty=1.,success_bonus=1.,reward_batch_size=2,
      actor=dict(d_model=32,nhead=4,num_encoder_layers=1,feature_hidden_dims=[32],transformer_dropout=0.),
      critic=dict(d_model=32,nhead=4,num_encoder_layers=1,feature_hidden_dims=[32],action_embedding_dim=32,pooling_strategy='first',transformer_dropout=0.),
      sac=dict(gamma=.995**8,compute_chunked_gamma=False,learning_starts=0,batch_size=2,target_entropy=0,num_critic_updates_per_actor_update=1,train_actor_with_kl_divergence=False))
    return dict(output=str(path),learner=learner,seed=42,torch_num_threads=1,execution=dict(actor_publish_updates=1,learner_update_hz=None),task='test',max_episode_seconds=60,action_control=dict(gripper_source='frozen_vla'),outcome_max_score=1,trajectories=1,max_episode_steps=16,max_source_gap_s=.25,gripper_threshold=80,save_timeout_s=2,recording_manifest=str(path/'native.jsonl'),updates_per_transition=1,log_every=1)

def begin(session):return session.request(dict(kind='begin',task='test',recording_episode_index=0))['episode_id']
def observe(session,episode,step):session.request(dict(kind='observe',episode_id=episode,observation=observation(step)))
def generate(session,episode,step,prefix):return session.request(dict(kind='prefetch',episode_id=episode,source_step=step,source_time=observation(step)['_residual_capture_time'],prefix=prefix))
def activate(session,episode,bundle):return session.request(dict(kind='activate',episode_id=episode,proposal_id=bundle['proposal_id']))
def published(session,episode,chunk,step):
    row=step%8;a=chunk['actions'][row].copy();a[[6,13]]=100
    return session.request(dict(kind='published',episode_id=episode,chunk_id=chunk['chunk_id'],row=row,source_time=observation(step)['_residual_capture_time'],action=a,publication_completed_at=observation(step)['_residual_capture_time']+.001))

def collect(session):
    episode=begin(session);future=None;chunk=None
    for step in range(16):
        observe(session,episode,step)
        if step==0:chunk=activate(session,episode,generate(session,episode,0,np.empty((0,14),np.float32)))
        elif step%8==0:chunk=activate(session,episode,future)
        if step%8==3:future=generate(session,episode,step,chunk['actions'][3:8])
        published(session,episode,chunk,step)
    session.request(dict(kind='end',episode_id=episode,observation=observation(16),prefix=[],reason='operator_stop'))
    return episode

def test_rtc_decisions_train_only_after_actual_publications_saved_manual_outcome_and_resume(tmp_path):
    cfg=settings(tmp_path);session=OnlineDSRL(cfg,Frozen(),Reward(),device='cpu')
    try:
        episode=collect(session);ep=session.episodes[0]
        assert [x.frame_indices for x in ep.transitions]==[list(range(4,12)),list(range(12,17))]
        assert session.learner_status['replay_chunks']==0
        session.request(dict(kind='score',recording_episode_index=0,fields=dict(score=0,max_score=1)))
        time.sleep(.05);assert session.learner_status['replay_chunks']==0
        Path(cfg['recording_manifest']).write_text(json.dumps(dict(episode_index=0,policy_episode_id=episode,length=16,score=0,max_score=1))+'\n')
        session.worker.result(30)
        assert session.training_error is None and session.completed==1
        assert session.learner_status==dict(replay_chunks=2,actor_updates=2)
        assert len(list((tmp_path/'replay'/episode).glob('step-*.npz')))==16
        restored=OnlineDSRL(cfg,Frozen(),Reward(),device='cpu')
        try:
            restored.resume(tmp_path/'ckpt/episode-0001.pt')
            assert restored.completed==1 and restored.environment_steps==16
            assert restored.learner_status==dict(replay_chunks=2,actor_updates=2)
            assert torch.equal(restored.agent.prior_rng.get_state(),session.agent.prior_rng.get_state())
        finally:restored.close()
        with pytest.raises(ValueError,match='budget'):begin(session)
    finally:session.close()


def test_resume_into_new_collection_preserves_inherited_environment_steps(tmp_path):
    import hashlib
    cfg=settings(tmp_path/'source');cfg['trajectories']=None
    session=OnlineDSRL(cfg,Frozen(),Reward(),device='cpu')
    try:
        episode=collect(session)
        session.request(dict(kind='score',recording_episode_index=0,fields=dict(score=0,max_score=1)))
        Path(cfg['recording_manifest']).write_text(json.dumps(dict(episode_index=0,policy_episode_id=episode,length=16,score=0,max_score=1))+'\n')
        session.worker.result(30)
        state=torch.load(tmp_path/'source/ckpt/episode-0001.pt',weights_only=False)
        target=dict(cfg,output=str(tmp_path/'continued'),recording_manifest=str(tmp_path/'continued/native.jsonl'))
        identity=hashlib.sha256(json.dumps(target,sort_keys=True).encode()).hexdigest()
        state['metadata'].update(config_sha256=identity,rollout_environment_steps_offset=16,wandb_run_id=None)
        state['rollout_state']['config_sha256']=identity
        path=tmp_path/'continued.pt';torch.save(state,path)
        restored=OnlineDSRL(target,Frozen(),Reward(),device='cpu')
        try:
            restored.resume(path)
            assert restored.environment_steps==16 and not restored.episodes
            assert restored.completed==1
            assert torch.load(tmp_path/'continued/rollout-state.pt',weights_only=False)['environment_steps']==16
            assert torch.equal(restored.agent.prior_rng.get_state(),session.agent.prior_rng.get_state())
        finally:restored.close()
    finally:session.close()

def test_warmup_uses_exact_dense_gaussian_prior_without_calling_actor(tmp_path):
    cfg=settings(tmp_path);cfg['learner']['sac']['learning_starts']=256
    session=OnlineDSRL(cfg,Frozen(),Reward(),device='cpu')
    def forbidden(*args,**kwargs):raise AssertionError('warmup called actor')
    session.agent.actor.act=forbidden
    try:
        episode=begin(session);observe(session,episode,0);bundle=generate(session,episode,0,[])
        session._check_io(session.active,wait=True)
        with np.load(tmp_path/'replay'/episode/f"chunk-{bundle['proposal_id']}.npz") as x:
            gen=torch.Generator(device='cpu').manual_seed(42);expected=torch.randn((50,32),generator=gen).numpy()
            np.testing.assert_array_equal(x['noise']*2,expected)
            np.testing.assert_array_equal(x['baseline_noise'],expected)
            np.testing.assert_array_equal(x['actions'],x['baseline_actions'])
            assert x['noise_source'].item()=='base_gaussian_warmup'
    finally:session.close()


def test_raw_frame_journal_avoids_deflate_and_preserves_exact_post_action_arrays(tmp_path):
    import zipfile
    cfg=settings(tmp_path)
    session=OnlineDSRL(cfg,Frozen(),Reward(),device='cpu')
    try:
        episode=collect(session)
        path=tmp_path/'replay'/episode/'step-000000.npz'
        with zipfile.ZipFile(path) as archive:
            assert all(x.compress_type==zipfile.ZIP_STORED for x in archive.infolist())
        with np.load(path,allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved['post_frame'],observation(1)['images']['cam_high'])
            np.testing.assert_array_equal(saved['next_state'],observation(1)['state'])
            assert saved['source_time']==observation(0)['_residual_capture_time']
            assert saved['next_source_time']==observation(1)['_residual_capture_time']
    finally:
        session.close()


def test_initial_preparation_has_no_executed_edge_and_uses_fresh_first_source(tmp_path):
    cfg=settings(tmp_path);session=OnlineDSRL(cfg,Frozen(),Reward(),device='cpu')
    try:
        episode=begin(session);observe(session,episode,0)
        bundle=generate(session,episode,0,[])
        fresh=observation(0);fresh['_residual_capture_time']+=.4
        fresh['_image_source_times']={k:fresh['_residual_capture_time'] for k in fresh['images']}
        fresh['images']={k:np.full_like(v,7) for k,v in fresh['images'].items()}
        session.request(dict(kind='observe',episode_id=episode,observation=fresh))
        chunk=activate(session,episode,bundle)
        assert session.active.published==0 and len(session.active.frames)==1
        assert np.all(session.active.frames[0]==7) and not session.active.transitions
        session.request(dict(kind='published',episode_id=episode,chunk_id=chunk['chunk_id'],row=0,
            source_time=fresh['_residual_capture_time'],action=chunk['actions'][0],publication_completed_at=101.))
        late=dict(fresh,_residual_capture_time=101.)
        with pytest.raises(ValueError,match='Discontinuous'):
            session.request(dict(kind='observe',episode_id=episode,observation=late))
    finally:session.close()


def test_recovered_prefix0_can_hold_beyond_source_deadline_but_published_edges_cannot(tmp_path):
    cfg=settings(tmp_path);session=OnlineDSRL(cfg,Frozen(),Reward(),device='cpu')
    try:
        episode=begin(session);observe(session,episode,0)
        chunk=activate(session,episode,generate(session,episode,0,[]))
        published(session,episode,chunk,0)
        session.request(dict(kind='censor',episode_id=episode,reason='source gap'))
        prepared=observation(1);prepared['_residual_capture_time']+=2
        prepared['_image_source_times']={k:prepared['_residual_capture_time'] for k in prepared['images']}
        session.request(dict(kind='observe',episode_id=episode,observation=prepared))
        bundle=session.request(dict(kind='prefetch',episode_id=episode,source_step=1,
            source_time=prepared['_residual_capture_time'],prefix=[]))
        fresh=dict(prepared,_residual_capture_time=prepared['_residual_capture_time']+.4)
        fresh['_image_source_times']={k:fresh['_residual_capture_time'] for k in fresh['images']}
        session.request(dict(kind='observe',episode_id=episode,observation=fresh))
        chunk=activate(session,episode,bundle)
        assert session.active.published==1 and session.active.segment_start==1
        assert session.active.error is None and session.active.pending is None
        session.request(dict(kind='published',episode_id=episode,chunk_id=chunk['chunk_id'],row=0,
            source_time=fresh['_residual_capture_time'],action=chunk['actions'][0],
            publication_completed_at=fresh['_residual_capture_time']+.001))
        late=dict(fresh,_residual_capture_time=fresh['_residual_capture_time']+.26)
        with pytest.raises(ValueError,match='Discontinuous'):
            session.request(dict(kind='observe',episode_id=episode,observation=late))
    finally:session.close()


@pytest.mark.parametrize('stopped', [False, True])
def test_discard_removes_trajectory_without_reward_training_or_budget_credit(tmp_path, stopped):
    cfg=settings(tmp_path);session=OnlineDSRL(cfg,Frozen(),Reward(),device='cpu')
    try:
        if stopped:
            episode=collect(session)
        else:
            episode=begin(session);observe(session,episode,0)
            chunk=activate(session,episode,generate(session,episode,0,[]))
            published(session,episode,chunk,0)
        reply=session.request(dict(kind='discard',episode_id=episode,recording_episode_index=0))
        assert reply['discarded'] and not (tmp_path/'replay'/episode).exists()
        assert not session.episodes and session.active is None and session.completed==0
        assert session.learner_status['replay_chunks']==0 and session.learner_status['actor_updates']==0
        assert not session.training_pending
        assert not (tmp_path/'metrics.jsonl').exists() and not Path(cfg['recording_manifest']).exists()
        restored=OnlineDSRL(cfg,Frozen(),Reward(),device='cpu')
        try:
            restored.resume(reply['checkpoint'])
            assert not restored.episodes and restored.environment_steps==session.environment_steps
            assert torch.equal(restored.agent.prior_rng.get_state(),session.agent.prior_rng.get_state())
        finally:restored.close()
        assert begin(session)!=episode  # Native index and approved budget can be reused.
    finally:session.close()


def test_discard_during_prefetch_cannot_recreate_deleted_trajectory(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    cfg=settings(tmp_path);frozen=Frozen();frozen.release=threading.Event()
    session=OnlineDSRL(cfg,frozen,Reward(),device='cpu')
    try:
        episode=begin(session);observe(session,episode,0)
        rng=session.agent.prior_rng.get_state().clone()
        with ThreadPoolExecutor(max_workers=1) as worker:
            future=worker.submit(generate,session,episode,0,[])
            assert frozen.entered.wait(1)
            session.request(dict(kind='discard',episode_id=episode,recording_episode_index=0))
            frozen.release.set()
            with pytest.raises(ValueError,match='Discarded'):
                future.result()
        assert not (tmp_path/'replay'/episode).exists()
        assert torch.equal(rng,session.agent.prior_rng.get_state())
        assert session.learner_status['replay_chunks']==0 and not session.episodes
    finally:
        frozen.release.set();session.close()

def test_slow_prefetch_does_not_hold_the_control_observe_publish_lock(tmp_path):
    frozen=Frozen();session=OnlineDSRL(settings(tmp_path),frozen,Reward(),device='cpu')
    try:
        episode=begin(session);observe(session,episode,0);chunk=activate(session,episode,generate(session,episode,0,[]))
        for step in range(3):
            if step:observe(session,episode,step)
            published(session,episode,chunk,step)
        observe(session,episode,3);frozen.entered.clear();frozen.release=threading.Event();errors=[]
        def work():
            try:generate(session,episode,3,chunk['actions'][3:8])
            except Exception as e:errors.append(e)
        worker=threading.Thread(target=work);worker.start();assert frozen.entered.wait(2)
        start=time.perf_counter();published(session,episode,chunk,3);observe(session,episode,4)
        assert time.perf_counter()-start<.1
        frozen.release.set();worker.join(3);assert not errors
    finally:
        if frozen.release:frozen.release.set()
        session.close()

def test_no_credit_for_missing_or_modified_publication_and_source_gaps(tmp_path):
    session=OnlineDSRL(settings(tmp_path),Frozen(),Reward(),device='cpu')
    try:
        episode=begin(session);observe(session,episode,0);chunk=activate(session,episode,generate(session,episode,0,[]))
        with pytest.raises(ValueError,match='source'):
            session.request(dict(kind='published',episode_id=episode,chunk_id=chunk['chunk_id'],row=0,source_time=99,action=chunk['actions'][0],publication_completed_at=100.001))
        assert session.learner_status['replay_chunks']==0
    finally:session.close()


def accept(session, episode, index):
    path = Path(session.settings['recording_manifest'])
    with path.open('a') as stream:
        stream.write(json.dumps(dict(episode_index=index,policy_episode_id=episode,length=16,
                                     score=0,max_score=1))+'\n')
    session.request(dict(kind='score',recording_episode_index=index,fields=dict(score=0,max_score=1)))


def test_reward_backlog_does_not_block_next_rollout_or_its_discard(tmp_path):
    class BlockedReward(Reward):
        def __init__(self):self.entered=threading.Event();self.release=threading.Event();self.ids=[]
        def predict(self,frames,indices,task,episode_id):
            self.ids.append(episode_id);self.entered.set();assert self.release.wait(10)
            return super().predict(frames,indices,task,episode_id)
    reward=BlockedReward();cfg=settings(tmp_path);cfg['trajectories']=2
    session=OnlineDSRL(cfg,Frozen(),reward,device='cpu')
    try:
        first=collect(session);accept(session,first,0)
        assert reward.entered.wait(3)
        started=time.perf_counter()
        second=session.request(dict(kind='begin',task='test',recording_episode_index=1))['episode_id']
        session.request(dict(kind='discard',episode_id=second,recording_episode_index=1))
        assert time.perf_counter()-started<.5
        assert session.training_pending and not (tmp_path/'replay'/second).exists()
        assert reward.ids==[first] and session.learner_status['replay_chunks']==0
        reward.release.set();session.worker.result(30)
        assert session.completed==1 and session.learner_status['replay_chunks']==2
        assert session.training_error is None and not session.training_pending
    finally:reward.release.set();session.close()


def test_rollout_actor_is_pinned_while_independent_learner_updates(tmp_path):
    cfg=settings(tmp_path);cfg['trajectories']=2;cfg['execution']['learner_update_hz']=1
    session=OnlineDSRL(cfg,Frozen(),Reward(),device='cpu')
    try:
        episode=collect(session);accept(session,episode,0)
        second=session.request(dict(kind='begin',task='test',recording_episode_index=1))
        pinned={key:value.clone() for key,value in session.agent.actor.state_dict().items()}
        session.worker.result(30)
        assert session.backend.process.pid!=__import__('os').getpid()
        assert all(torch.equal(value,pinned[key]) for key,value in session.agent.actor.state_dict().items())
        assert session.episodes[1].policy_version==second['policy_version']
        session.request(dict(kind='discard',episode_id=second['episode_id'],recording_episode_index=1))
        next_ep=session.request(dict(kind='begin',task='test',recording_episode_index=1))
        assert next_ep['actor_updates']==2 and next_ep['policy_version']>second['policy_version']
        assert any(not torch.equal(value,pinned[key]) for key,value in session.agent.actor.state_dict().items())
        # Checkpoint restores optimizer and training RNG exactly as well.
        from process.r1lite_dsrl import R1LiteDSRL
        expected=None
        for _ in range(2):
            with R1LiteDSRL(None,None,cfg['learner'],'cpu') as agent:
                agent.load_checkpoint(session.latest_checkpoint)
                agent.train_after_episode(agent.buffer.size())
                result={key:value.clone() for key,value in agent.actor.state_dict().items()}
                if expected is None:expected=result
                else:assert all(torch.equal(value,expected[key]) for key,value in result.items())
    finally:session.close()


def test_source_recovery_keeps_episode_and_trains_only_windows_within_each_segment(tmp_path):
    cfg=settings(tmp_path);cfg['max_episode_steps']=64
    session=OnlineDSRL(cfg,Frozen(),Reward(),device='cpu')
    try:
        episode=begin(session);future=None
        for step in range(14):
            observe(session,episode,step)
            if step==0:chunk=activate(session,episode,generate(session,episode,0,[]))
            elif step%8==0:chunk=activate(session,episode,future)
            if step%8==3:future=generate(session,episode,step,chunk['actions'][3:8])
            published(session,episode,chunk,step)
        session.request(dict(kind='censor',episode_id=episode,reason='source clock gap'))
        ep=session.active
        assert ep is not None and ep.episode_id==episode and not ep.closed and ep.error is None
        assert [t.frame_indices for t in ep.transitions]==[list(range(4,12))]
        assert ep.segment_start==14 and ep.pending is None
        def obs(step):
            v=observation(step);v['_residual_capture_time']+=2
            v['_image_source_times']={key:v['_residual_capture_time'] for key in v['images']}
            return v
        for local in range(16):
            step=14+local;v=obs(step)
            session.request(dict(kind='observe',episode_id=episode,observation=v))
            if local==0 or local%8==3:
                reply=session.request(dict(kind='prefetch',episode_id=episode,source_step=step,
                    source_time=v['_residual_capture_time'],prefix=[] if local==0 else chunk['actions'][3:8]))
                if local==0:chunk=activate(session,episode,reply)
                else:future=reply
            if local and local%8==0:chunk=activate(session,episode,future)
            row=local%8
            session.request(dict(kind='published',episode_id=episode,chunk_id=chunk['chunk_id'],row=row,
                source_time=v['_residual_capture_time'],action=chunk['actions'][row],
                publication_completed_at=v['_residual_capture_time']+.001))
        session.request(dict(kind='end',episode_id=episode,observation=obs(30),prefix=[],reason='operator_stop'))
        assert [t.frame_indices for t in ep.transitions]==[list(range(4,12)),list(range(18,26)),list(range(26,31))]
        assert ep.published==30 and all(frame is not None for frame in ep.frames)
        session._check_io(ep,wait=True)
        assert (tmp_path/'replay'/episode/'censored-step-000013.npz').exists()
        assert not (tmp_path/'replay'/episode/'step-000013.npz').exists()
        restored=OnlineDSRL(cfg,Frozen(),Reward(),device='cpu')
        try:
            restored.resume(session.latest_checkpoint)
            assert len(restored.episodes[0].frames)==31
            assert all(np.array_equal(a,b) for a,b in zip(restored.episodes[0].frames,ep.frames))
        finally:restored.close()
        accept(session,episode,0);session.worker.result(30)
        assert session.training_error is None and session.learner_status['replay_chunks']==3
    finally:session.close()


@pytest.mark.parametrize('recover',[False,True])
def test_native_rtc_rpc_and_three_video_roundtrip(tmp_path,recover):
    import os,subprocess
    from openpi_client import msgpack_numpy
    from websockets.sync.server import serve
    cfg=settings(tmp_path);cfg['save_timeout_s']=15;cfg['recording_manifest']=str(tmp_path/'native/meta/episodes.jsonl')
    if recover:cfg['max_episode_steps']=64
    learner=OnlineDSRL(cfg,Frozen(),Reward(),device='cpu')
    def handler(connection):
        packer=msgpack_numpy.Packer()
        connection.send(packer.pack(dict(control_hz=15,rtc_delay=5,max_source_gap_s=.25,actor_deadline_s=1/3)))
        for data in connection:
            try:reply=learner.request(msgpack_numpy.unpackb(data))
            except Exception as error:reply=dict(ok=False,error=str(error))
            connection.send(packer.pack(reply))
    root=Path(__file__).resolve().parents[2];native=root.parent/'DenseRL'
    try:
        with serve(handler,'127.0.0.1',0,max_size=None,compression=None) as server:
            worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
            env=dict(os.environ,PYTHONPATH=f'{native}/client/src:{root}',OMP_NUM_THREADS='1')
            result=subprocess.run([str(native/'.venv/bin/python'),str(root/'tests/process/native_dsrl_roundtrip.py'),str(server.socket.getsockname()[1]),str(tmp_path/'native'),*(['recover'] if recover else [])],env=env,timeout=40,capture_output=True,text=True)
            server.shutdown();worker.join(3)
            assert result.returncode==0,result.stdout+result.stderr
        learner.worker.result(30)
        assert learner.training_error is None and learner.completed==1
        assert learner.learner_status['replay_chunks']==(3 if recover else 2)
        if recover:
            assert len(learner.episodes[0].source_breaks)==1
            assert learner.episodes[0].published==28
        assert len(list((tmp_path/'native').glob('videos/chunk-000/*/episode_000000.mp4')))==3
    finally:learner.close()
