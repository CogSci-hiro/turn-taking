"""Final partner-controlled subject-intercept lmeEEG with dyad WCR-S inference."""
from __future__ import annotations
import json, os, shutil, tempfile, time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
import h5py, numpy as np, pandas as pd
from turntaking.release.contract import step1_epoch_directory
from .lmeeeg_exploratory import (_prepare_tfce_adjacency, build_spatial_adjacency, load_yaml,
    mne_two_sided_tfce, runtime_audit, sha256_file, sha256_json)
from .lmeeeg_preliminary import fit_preliminary_lmeeeg
from .lmeeeg_resumable import (_atomic_json,_atomic_npy,_atomic_npz,_directory_size_gib,
    _acquire_lock,_load_signal_checkpoints,_peak_rss_gib,_valid_fit_checkpoint,_write_fit_checkpoint)

ROLE='final_partner_controlled_subject_intercept_lmeeeg'
SIGNALS=('erp_voltage','log_alpha_power','log_beta_power')
TERMS=('latency','log_self_duration')
CONTINUOUS=('latency','log_self_duration','log_other_duration','partner_speech_fraction','run','time_within_run')

def _decode(a): return tuple(x.decode() if isinstance(x,bytes) else str(x) for x in a)
def _hash_check(path, expected, label):
    actual=sha256_file(path)
    if actual!=expected: raise RuntimeError(f'{label} hash mismatch')
    return actual
def _paths(cfg):
    step=Path(cfg['inputs']['step1_manifest']); hand=Path(cfg['inputs']['partner_handoff'])
    s=json.loads(step.read_text()); h=json.loads(hand.read_text()); root=step1_epoch_directory(s)
    return {'step':step,'handoff':hand,'metadata':Path(h['event_metadata']),'epochs':root/'paired_epochs.h5','paired':root/'paired_event_metadata.csv','full':Path(cfg['inputs']['full_lmm_output'])}
def _preflight(out,cfg):
    import psutil
    out.parent.mkdir(parents=True,exist_ok=True); disk=shutil.disk_usage(out.parent).free/2**30; mem=psutil.virtual_memory().available/2**30
    observed_complete=len(list((out/'checkpoints'/'observed_fits').glob('*/*.json')))==192
    key='minimum_resume_free_disk_gib_after_all_observed_checkpoints' if observed_complete else 'minimum_free_disk_gib'
    if disk<float(cfg['execution'][key]): raise RuntimeError(f'free disk {disk:.2f} GiB below {key} bound')
    if mem<float(cfg['execution']['minimum_available_memory_gib']): raise RuntimeError(f'available memory {mem:.2f} GiB below bound')
    return {'free_disk_gib':disk,'available_memory_gib':mem,'workers':1,'numerical_threads':1,'observed_checkpoints_complete_at_preflight':observed_complete,'disk_bound_used':key}
def _load_and_freeze(cfg,path,out):
    hand=json.loads(path['handoff'].read_text()); frozen=json.loads((path['full']/'frozen_model_input_scaling.json').read_text())
    hashes={'step1_manifest':_hash_check(path['step'],hand['step1_manifest_sha256'],'step1 manifest'),
            'partner_metadata':_hash_check(path['metadata'],hand['event_metadata_sha256'],'partner metadata'),
            'epochs':_hash_check(path['epochs'],frozen['input_hashes']['epochs'],'epochs'),
            'paired_metadata':_hash_check(path['paired'],frozen['input_hashes']['paired_metadata'],'paired metadata')}
    meta=pd.read_csv(path['metadata']); paired=pd.read_csv(path['paired'],usecols=['event_id'])
    with h5py.File(path['epochs'],'r') as h:
        ids=_decode(h['event_ids'][:]); channels=_decode(h['channel_names'][:]); outcomes=_decode(h['outcome_names'][:]); times=np.asarray(h['epoch_time_seconds'][:],float)
        indices=np.flatnonzero((times>=-2)&(times<0)); valid=np.asarray(h['valid_lag_mask'][:,:,indices],bool).all(); shape=list(h['adjusted'].shape)
    if tuple(meta.event_id.astype(str))!=ids or tuple(paired.event_id.astype(str))!=ids: raise RuntimeError('event alignment mismatch')
    counts={'events':len(meta),'participants':meta.subject_id.nunique(),'participant_runs':len(meta[['subject_id','run']].drop_duplicates()),'dyads':meta.dyad_id.nunique()}
    if counts!={'events':12017,'participants':31,'participant_runs':243,'dyads':17} or len(channels)!=64 or len(indices)!=128 or outcomes!=SIGNALS or not valid: raise RuntimeError(f'canonical contract mismatch: {counts}')
    constants=pd.read_csv(path['full']/'scaling_constants.csv'); scaled=meta.copy()
    for row in constants.itertuples(index=False):
        raw=meta[row.predictor].to_numpy(float)
        if not np.isclose(raw.mean(),row.mean,rtol=0,atol=1e-13) or not np.isclose(raw.std(ddof=0),row.population_sd,rtol=0,atol=1e-13): raise RuntimeError(f'scaling mismatch: {row.predictor}')
        scaled[row.predictor]=(raw-row.mean)/row.population_sd
    levels=cfg['model']['partner_speech_act_levels']; scaled['partner_speech_act']=pd.Categorical(meta.partner_speech_act,categories=levels,ordered=True)
    from lmeeeg.core.design import build_design_spec
    types={x:'numeric' for x in CONTINUOUS}; types.update(partner_speech_act='categorical',subject_id='group')
    design=build_design_spec(scaled,cfg['model']['formula'],types); X=np.asarray(design.fixed_design_matrix,float); names=list(design.fixed_column_names)
    if np.linalg.matrix_rank(X)!=X.shape[1] or names[0]!='Intercept': raise RuntimeError('invalid fixed design')
    expected={f'partner_speech_act[T.{x}]' for x in levels[1:]}
    if not expected.issubset(names): raise RuntimeError('partner treatment coding/reference mismatch')
    scaled.to_csv(out/'scaled_model_metadata.csv.gz',index=False,compression='gzip'); constants.to_csv(out/'reused_scaling_constants.csv',index=False)
    _atomic_npz(out/'fixed_design_matrix.npz',matrix=X,column_names=np.asarray(names),event_ids=np.asarray(ids))
    np.save(out/'statistical_time_indices.npy',indices); np.save(out/'statistical_times_s.npy',times[indices]); (out/'channel_names.json').write_text(json.dumps(channels,indent=2)+'\n')
    freeze={'status':'frozen_before_corrected_results','counts':counts,'shape':shape,'hashes':hashes,'event_order_sha256':hand['event_order_sha256'],'formula':cfg['model']['formula'],'random_effects':'subject_id random intercept only','dyad_effects':False,'random_slopes':False,'design_columns':names,'design_shape':list(X.shape),'design_rank':int(np.linalg.matrix_rank(X)),'scaling_source':str(path['full']/'scaling_constants.csv'),'statistical_range':[float(times[indices[0]]),float(times[indices[-1]])],'preprocessing':{'baseline':False,'detrend':False,'additional_filter':False}}
    freeze['signature']=sha256_json(freeze); _atomic_json(out/'frozen_analysis.json',freeze)
    return meta,scaled,design,indices,times[indices],channels,freeze
def _schedule(meta,cfg,out):
    labels=sorted(meta.dyad_id.astype(str).unique()); codes=pd.Categorical(meta.dyad_id.astype(str),categories=labels).codes
    signs=[]; seeds=[]
    for term in TERMS:
        seed=int(cfg['inference']['seeds'][term]); seeds.append(seed); signs.append(np.random.default_rng(seed).choice(np.array([-1,1],np.int8),size=(1000,17)))
    arr=np.stack(signs); _atomic_npz(out/'dyad_rademacher_schedule.npz',signs=arr,seeds=np.asarray(seeds,dtype=np.uint64),dyad_labels=np.asarray(labels))
    return arr,codes,labels
def _synthetic_check(out):
    rng=np.random.default_rng(7719); G=17;n=20;clusters=np.repeat(np.arange(G),n); z=rng.normal(size=G*n); x=.45*z+rng.normal(size=G*n); X=np.column_stack([np.ones(G*n),x,z]); e=np.repeat(rng.normal(size=G),n)+rng.normal(size=G*n); base=1.2*z+e; Y=np.column_stack([base, .7*base+rng.normal(size=G*n), -.4*base+rng.normal(size=G*n), rng.normal(size=G*n)])
    pkg=_wcrs_prepare(Y,X,clusters,1); w=rng.choice([-1,1],size=(19,G)); ts=np.stack([_wcrs_t(pkg,a) for a in w])
    transformed=w[0,clusters,None]*Y; same_block=all(np.array_equal(transformed[clusters==g],w[0,g]*Y[clusters==g]) for g in range(G))
    X1=np.delete(X,1,axis=1); direct=[]
    for g in range(G):
        take=clusters==g; Xg=X[take]; X1g=X1[take]; Yg=Y[take]
        blo=np.linalg.solve(X1.T@X1-X1g.T@X1g,X1.T@Y-X1g.T@Yg); direct.append(Xg.T@Yg-Xg.T@X1g@blo)
    score_error=float(np.max(np.abs(pkg['modified_scores']-np.stack(direct))))
    report={'passed':bool(np.isfinite(ts).all() and pkg['modified_scores'].shape==(17,3,4) and same_block and score_error==0.0),'partial_null':'x is tested at zero while z, representing the other tested predictor, has coefficient 1.2 and is retained in the reduced nuisance design','tested_x_observed_coefficients':pkg['beta'].tolist(),'modified_score_direct_reconstruction_max_abs_difference':score_error,'serial_overlap_check':'one multiplier applies to every row and every synthetic field in a dyad; row order and within-dyad products are unchanged','synthetic_fields':4,'resamples':19,'calibration_claim':False}
    _atomic_json(out/'synthetic_structural_checks.json',report)
    if not report['passed']: raise RuntimeError('synthetic WCR-S structural check failed')
def _wcrs_prepare(Y,X,clusters,j):
    Y=np.asarray(Y,float); X=np.asarray(X,float); G=int(np.max(clusters))+1; N,K=X.shape; inv=np.linalg.inv(X.T@X); beta=inv@(X.T@Y); u=Y-X@beta; xgx=[]; unrestricted=[]
    X1=np.delete(X,j,axis=1); x1ty=X1.T@Y; x1tx=X1.T@X1; modified=[]
    for g in range(G):
        take=clusters==g; Xg=X[take]; Yg=Y[take]; X1g=X1[take]; xgx.append(Xg.T@Xg); unrestricted.append(Xg.T@u[take])
        blo=np.linalg.solve(x1tx-X1g.T@X1g,x1ty-X1g.T@Yg); modified.append(Xg.T@Yg-Xg.T@X1g@blo)
    a=inv[j]; ug=np.stack(unrestricted); factor=G/(G-1)*(N-1)/(N-K); projected=np.einsum('k,gkp->gp',a,ug); se=np.sqrt(factor*np.sum(projected**2,axis=0)); t=np.divide(beta[j],se,out=np.zeros_like(se),where=se>0)
    return {'beta':beta[j],'t':t,'modified_scores':np.stack(modified),'xgx':np.stack(xgx),'inv':inv,'j':j,'factor':factor}
def _wcrs_t(pkg,weights):
    j=int(np.asarray(pkg['j']).item()); s=np.einsum('g,gkp->kp',weights,pkg['modified_scores']); delta=pkg['inv']@s; a=pkg['inv'][j]; vals=[]
    for g,w in enumerate(weights): vals.append(a@(w*pkg['modified_scores'][g]-pkg['xgx'][g]@delta))
    se=np.sqrt(float(np.asarray(pkg['factor']).item())*np.sum(np.stack(vals)**2,axis=0)); return np.divide(delta[j],se,out=np.zeros_like(se),where=se>0)
def _fit_observed(cfg,path,out,scaled,design,indices,freeze):
    cp=out/'checkpoints'/'observed_fits'; retries=tuple(cfg['model']['optimizer_retries']); order=[]
    pilots=set(cfg['execution']['pilot_channels'])
    for c in sorted(pilots):
        for si,signal in enumerate(SIGNALS): order.append((si,signal,c))
    for si,signal in enumerate(SIGNALS):
        for c in range(64):
            if c not in pilots: order.append((si,signal,c))
    pilot_rows=[]
    with h5py.File(path['epochs'],'r') as h:
        for si,signal,c in order:
            signature=sha256_json({'freeze':freeze['signature'],'signal':signal,'channel':c,'retries':retries})
            if _valid_fit_checkpoint(cp,signal=signal,channel_index=c,signature=signature,n_events=12017,n_times=128): continue
            start=time.monotonic(); eeg=np.asarray(h['adjusted'][si,:,c:c+1,indices],float)
            fit=fit_preliminary_lmeeeg(eeg,scaled,grouping_terms=('subject_id',),formula=cfg['model']['formula'],variable_types={**{x:'numeric' for x in CONTINUOUS},'partner_speech_act':'categorical','subject_id':'group'},optimizer_retries=retries)
            elapsed=time.monotonic()-start; _write_fit_checkpoint(cp,signal=signal,channel_index=c,fit=fit,signature=signature,elapsed_seconds=elapsed)
            if fit.convergence_summary.n_failed: raise RuntimeError(f'unresolved observed fit: {signal} channel {c}')
            if c in pilots:
                pilot_rows.append({'signal':signal,'channel':c,'elapsed_seconds':elapsed,'peak_rss_gib':_peak_rss_gib()}); pd.DataFrame(pilot_rows).to_csv(out/'timing_pilot.csv',index=False)
                if len(pilot_rows)==len(SIGNALS)*len(pilots):
                    checkpoint=cp/signal/f'channel_{c:02d}.npz'; before=sha256_file(checkpoint); valid=_valid_fit_checkpoint(cp,signal=signal,channel_index=c,signature=signature,n_events=12017,n_times=128)
                    _atomic_json(out/'observed_checkpoint_resume_verification.json',{'passed':bool(valid and before==sha256_file(checkpoint)),'checkpoint':str(checkpoint),'unchanged_sha256':before})
            print(json.dumps({'observed':signal,'channel':c,'elapsed_seconds':elapsed}),flush=True)
    return cp
def _prepare_scores(cfg,out,cp,design,codes,channels,times):
    X=np.asarray(design.fixed_design_matrix,float); names=list(design.fixed_column_names); all_maps={}; score_root=out/'wcrs_scores'; score_root.mkdir(exist_ok=True)
    diagnostics=[]; reconstruction=[]; tolerance=float(cfg['inference']['marginal_float32_coefficient_reconstruction_abs_tolerance'])
    for signal in SIGNALS:
        marginal,maps,diag=_load_signal_checkpoints(cp,signal,n_events=12017,n_channels=64,n_times=128); diagnostics.append(diag.assign(signal_name=signal)); Y=marginal.reshape(12017,-1)
        maps['channel_names']=np.asarray(channels); maps['time_seconds']=times
        maps['stored_signal_unit']=np.asarray('volts' if signal=='erp_voltage' else 'log-power')
        maps['display_coefficient_unit']=np.asarray('microvolts per predictor SD' if signal=='erp_voltage' else 'log-power per predictor SD')
        for term in TERMS:
            pkg=_wcrs_prepare(Y,X,codes,names.index(term)); maps[f'wcrs_cv1_t__{term}']=pkg['t'].reshape(64,128); maps[f'wcrs_coefficient__{term}']=pkg['beta'].reshape(64,128)
            maps[f'wcrs_coefficient_display__{term}']=maps[f'wcrs_coefficient__{term}']*(1e6 if signal=='erp_voltage' else 1.0)
            diff=float(np.max(np.abs(maps[f'marginal_ols_coefficient__{term}']-maps[f'wcrs_coefficient__{term}'])))
            reconstruction.append({'signal':signal,'predictor':term,'maximum_absolute_difference':diff,'absolute_tolerance':tolerance,'passed':diff<=tolerance})
            pd.DataFrame(reconstruction).to_csv(out/'marginal_coefficient_reconstruction.csv',index=False)
            if diff>tolerance: raise RuntimeError(f'marginal coefficient reconstruction failed: {signal}/{term} {diff}')
            _atomic_npz(score_root/f'{signal}__{term}.npz',modified_scores=pkg['modified_scores'],xgx=pkg['xgx'],inv=pkg['inv'],j=np.asarray(pkg['j']),factor=np.asarray(pkg['factor']))
        _atomic_npz(out/f'observed_maps__{signal}.npz',**maps); all_maps[signal]=maps; del marginal,Y
    pd.concat(diagnostics,ignore_index=True).to_csv(out/'observed_fit_diagnostics.csv.gz',index=False,compression='gzip'); return all_maps
def _load_pkg(path):
    with np.load(path,allow_pickle=False) as z:return {k:np.asarray(z[k]) for k in z.files}
def _nulls(cfg,out,schedule,spatial):
    threshold={k:float(cfg['inference']['tfce'][k]) for k in ('start','step')}; maxima={}; null_root=out/'checkpoints'/'null'; prepared=_prepare_tfce_adjacency(spatial,n_channels=64,n_times=128)
    for fi,term in enumerate(TERMS):
        pkgs={s:_load_pkg(out/'wcrs_scores'/f'{s}__{term}.npz') for s in SIGNALS}; vals=np.full(1000,np.nan)
        for b in range(1000):
            dest=null_root/term/f'resample_{b:04d}'; identity={'term':term,'resample':b,'signs':schedule[fi,b].tolist(),'method':'WCR-S_CV1_v1'}; sig=sha256_json(identity)
            if (dest/'COMPLETE').is_file():
                saved=json.loads((dest/'maximum.json').read_text());
                if saved['signature']!=sig: raise RuntimeError(f'incompatible null checkpoint {dest}')
                vals[b]=saved['maximum']; continue
            local=[]
            for signal in SIGNALS:
                stat=_wcrs_t(pkgs[signal],schedule[fi,b]).reshape(64,128); tfce=mne_two_sided_tfce(stat,prepared_adjacency=prepared,threshold=threshold); local.append(float(np.max(np.abs(tfce))))
            tmp=dest.parent/f'.resample_{b:04d}.tmp'
            if tmp.exists(): shutil.rmtree(tmp)
            tmp.mkdir(parents=True,exist_ok=False); _atomic_json(tmp/'maximum.json',{'signature':sig,'maximum':max(local),'signal_maxima':dict(zip(SIGNALS,local))}); (tmp/'COMPLETE').write_text(sig+'\n'); tmp.replace(dest); vals[b]=max(local)
            if b<5 or (b+1)%50==0: print(json.dumps({'null_term':term,'completed':b+1}),flush=True)
        _atomic_npy(out/f'null_maxima__{term}.npy',vals); maxima[term]=vals
    return maxima,prepared,threshold
def _finalize(cfg,path,out,maps,maxima,prepared,threshold,channels,times):
    rows=[]
    for signal in SIGNALS:
        for term in TERMS:
            obs=mne_two_sided_tfce(maps[signal][f'wcrs_cv1_t__{term}'],prepared_adjacency=prepared,threshold=threshold); p=(1+(maxima[term][:,None,None]>=np.abs(obs)[None]).sum(0))/1001; final=np.minimum(1,2*p)
            maps[signal][f'observed_tfce__{term}']=obs; maps[signal][f'within_predictor_p__{term}']=p; maps[signal][f'final_corrected_p__{term}']=final
            loc=np.unravel_index(np.argmin(final),final.shape); rows.append({'predictor':term,'signal':signal,'minimum_final_p':float(final[loc]),'channel':channels[loc[0]],'time_s':float(times[loc[1]]),'nodes_p_le_0_05':int((final<=.05).sum()),'coefficient_at_min_native':float(maps[signal][f'wcrs_coefficient__{term}'][loc]),'coefficient_at_min_display':float(maps[signal][f'wcrs_coefficient_display__{term}'][loc]),'coefficient_units':'microvolts per predictor SD' if signal=='erp_voltage' else 'log-power per predictor SD','cluster_t_at_min':float(maps[signal][f'wcrs_cv1_t__{term}'][loc])})
        _atomic_npz(out/f'final_maps__{signal}.npz',**maps[signal])
    table=pd.DataFrame(rows); table.to_csv(out/'predictor_signal_summary.csv',index=False)
    _compare_full(path,out,maps); return table
def _compare_full(path,out,maps):
    full=pd.read_csv(path['full']/'observed_fixed_effects.csv.gz'); rows=[]
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(13,8),constrained_layout=True)
    for ti,term in enumerate(TERMS):
        for si,signal in enumerate(SIGNALS):
            selected=full[(full.outcome==signal)&(full.term==term)].sort_values(['channel_index','time_index_within_mask'])
            if len(selected)!=8192: raise RuntimeError(f'full-LMM comparison grid incomplete: {signal}/{term}')
            coef=selected.estimate.to_numpy().reshape(64,128); lm=maps[signal][f'wcrs_coefficient__{term}'].copy()
            if signal=='erp_voltage': lm*=1e6
            a=coef.ravel();b=lm.ravel(); rows.append({'predictor':term,'signal':signal,'units':'microvolts per SD' if signal=='erp_voltage' else 'log-power per SD','map_correlation':float(np.corrcoef(a,b)[0,1]),'sign_agreement':float(np.mean(np.sign(a)==np.sign(b))),'median_absolute_difference':float(np.median(np.abs(a-b))),'rmse':float(np.sqrt(np.mean((a-b)**2)))})
            axes[ti,si].scatter(a,b,s=2,alpha=.2); axes[ti,si].axline((0,0),slope=1,color='black',lw=.7); axes[ti,si].set_title(f'{term} × {signal}'); axes[ti,si].set_xlabel('full-LMM coefficient'); axes[ti,si].set_ylabel('lmeEEG marginal OLS coefficient')
    pd.DataFrame(rows).to_csv(out/'full_lmm_descriptive_comparison.csv',index=False); fig.savefig(out/'full_lmm_descriptive_comparison.png',dpi=200); fig.savefig(out/'full_lmm_descriptive_comparison.pdf'); plt.close(fig)
def run(config_path):
    os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
    started=time.monotonic(); cfg=load_yaml(Path(config_path));
    if cfg.get('role')!=ROLE: raise ValueError('wrong role')
    out=Path(cfg['execution']['output_dir']).resolve(); pre=_preflight(out,cfg); out.mkdir(parents=True,exist_ok=True); lock=out/'.active.lock'
    if lock.exists(): raise RuntimeError('active run lock exists')
    _acquire_lock(lock)
    try:
        path=_paths(cfg); meta,scaled,design,indices,times,channels,freeze=_load_and_freeze(cfg,path,out); schedule,codes,dyads=_schedule(meta,cfg,out); _synthetic_check(out)
        spatial,adjmeta=build_spatial_adjacency(channels,cfg['inference']['adjacency']); cp=_fit_observed(cfg,path,out,scaled,design,indices,freeze); maps=_prepare_scores(cfg,out,cp,design,codes,channels,times)
        maxima,prepared,threshold=_nulls(cfg,out,schedule,spatial); table=_finalize(cfg,path,out,maps,maxima,prepared,threshold,channels,times)
        elapsed=time.monotonic()-started
        prior_summary = json.loads((out/'summary.json').read_text()) if (out/'summary.json').exists() else {}
        production_compute_elapsed = float(prior_summary.get('production_compute_elapsed_seconds', prior_summary.get('elapsed_seconds', elapsed)))
        observed_fit_worker_seconds=sum(float(json.loads(p.read_text())['elapsed_seconds']) for p in (out/'checkpoints'/'observed_fits').glob('*/*.json'))
        summary={'status':'complete','events':12017,'participants':31,'participant_runs':243,'dyads':17,'signals':3,'nodes':24576,'resamples_per_predictor':1000,'unresolved_nodes':0,'elapsed_seconds':elapsed,'observed_fit_worker_seconds':observed_fit_worker_seconds,'production_compute_elapsed_seconds':production_compute_elapsed,'component_compute_seconds_total':observed_fit_worker_seconds+production_compute_elapsed,'peak_rss_gib':_peak_rss_gib(),'storage_gib':_directory_size_gib(out),'minimum_final_p':float(table.minimum_final_p.min()),'corrected_inference':'WCR-S conditional on one-time lmeEEG marginalisation'}
        _atomic_json(out/'summary.json',summary); _atomic_json(out/'provenance.json',{'config':str(Path(config_path).resolve()),'config_sha256':sha256_file(config_path),'freeze':freeze,'preflight':pre,'software':runtime_audit(),'method':'predictor-specific WCR-S with CV1 t; dyad Rademacher weights shared over all rows/signals/channels/times; subject random intercepts estimated once and held fixed','assumptions':['independent dyads','linear marginal regression correctly specified under each conditional null','wild-cluster score approximation with 17 clusters','one-time random-intercept marginalisation treated as fixed'],'units':{'erp_voltage_native':'volts','erp_voltage_display_coefficients':'microvolts per predictor SD','power_coefficients':'log-power per predictor SD'},'adjacency':adjmeta,'tfce':threshold,'two_family_correction':'p_final=min(1,2*p_within_predictor_family)','inference_not_claimed_for_full_lmm':True})
        _verify(out,table,schedule,maxima); return summary
    finally: lock.unlink(missing_ok=True)
def _verify(out,table,schedule,maxima):
    reconstruction=0.0
    for signal in SIGNALS:
        with np.load(out/f'final_maps__{signal}.npz',allow_pickle=False) as maps:
            for term in TERMS:
                expected=np.minimum(1,2*(1+(maxima[term][:,None,None]>=np.abs(maps[f'observed_tfce__{term}'])[None]).sum(0))/1001)
                reconstruction=max(reconstruction,float(np.max(np.abs(expected-maps[f'final_corrected_p__{term}']))))
    checks={'schedule_shape':schedule.shape==(2,1000,17),'schedule_rademacher':bool(np.isin(schedule,[-1,1]).all()),'six_summary_rows':len(table)==6,'all_null_complete':all(np.isfinite(x).all() for x in maxima.values()),'plus_one_floor':bool((table.minimum_final_p>=2/1001).all()),'observed_diagnostics_complete':not pd.read_csv(out/'observed_fit_diagnostics.csv.gz').converged.astype(bool).eq(False).any(),'independent_p_reconstruction_max_abs_difference':reconstruction,'independent_p_reconstruction_exact':reconstruction==0.0}
    boolean_checks = [value for key, value in checks.items() if key != 'independent_p_reconstruction_max_abs_difference']
    checks['passed']=all(boolean_checks); _atomic_json(out/'verification.json',checks)
    if not checks['passed']: raise RuntimeError(f'verification failed: {checks}')
