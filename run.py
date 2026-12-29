"""Choir Lab • waveform-only inference. The reference comparison is a separate program."""
import argparse,os,sys,subprocess,math,time,tempfile,shutil,csv,json,hashlib,platform,wave
from datetime import datetime,timezone
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import numpy as np,scipy
from scipy.io import wavfile
from scipy.signal import resample_poly

ROOT=Path(__file__).resolve().parent
ENGINE=ROOT/'engine'
STAGES=('rerun ownership temporal candidates relink ear attacks joint pulse_v1 identity_a identity_b identity_c combine_v3 repeats_d dense_e combined '
        'voice_g pitch_infer resolve assign octave_j upper_i attacks_k meter fusion clarity tenor_m imitator_l consonants spatial_q chorus_r ensemble accompanied').split()
OUTPUTS={'Previous':'combined_v4input','Voice paths':'voice_g','Phrase tracking':'phrase_tracking','Chord changes':'chord_changes',
         'Conservative':'restored_s','Voice leading':'contour_sound_s','Repeated vowels':'sy_slow','Joint attacks':'rhy_pairs','Full chords':'broad','Long phrases':'legato','Timing':'timing','Inner voices':'inner','Long holds':'held','Reattacks':'attacked','Spectral timing':'single_clock','Refined':'refined'}
METHODS={
 'Previous':'Original Phrase Lab recommendation, rerun from the same waveform.',
 'Voice paths':'Estimate tuning and track up to two simultaneous pitches per section. This pass favors coverage.',
 'Phrase tracking':'Separate upper entrances and recover low fundamentals. Repeated syllables need support in the recording.',
 'Chord changes':'Track two tenor and two bass pitches independently as the chord changes.',
 'Conservative':'Combine compatible changes supported by local pitch, timing and stereo evidence.',
 'Voice leading':'Compare alternative chord positions and follow a moving line in parallel with the upper part.',
 'Repeated vowels':'Use recurring changes in the upper harmonics to distinguish syllables on a sustained note.',
 'Joint attacks':'Separate changing lower chords from staggered upper entrances and follow repeated consonant patterns.',
 'Full chords':'Follow section entrances independently, retaining reattacks supported by changes in the lower harmonics.',
 'Long phrases':'Use longer holds in accompaniment under staggered entrances. Recheck upper crossings with spatial and timbral cues.',
 'Timing':'Earlier timing method. Match a shared pulse to near-simultaneous notes in each chord.',
 'Inner voices':'Test tenor and bass assignments against local spatial and harmonic measurements. Follow the shape of the vowel on sustained tones.',
 'Long holds':'Test a sustained lower octave across an approaching unison and fit the harmony to the recording.',
 'Reattacks':'Recheck upper and lower octaves independently. Look for recurring changes in the vowel spectrum inside sustained chords.',
 'Spectral timing':'Use the earlier harmonic transition model on its own to time the notes.',
 'Refined':'Recheck lower chords for octave and room resonance errors. Balance two rubato estimates from harmonic transitions and vowel onsets. Other recordings can use separate sustained or isolated chord models.'}
WEIGHTS=['pitch_model.npz','wide.npz','sustain.npz','acoustic.npz','voicing_ab.npz','chamber.npz','phrasing.npz']
SUPPORT=('pitch_model polyphony shared arranger reprise_n harmony pattern backing worker parallel echo_vowels echo_chords '
         'lateral_u stationary sonority_s vertical fluid_y cantus_t pulse_v middle_w legato together choir_paths tonality '
         'voicing counter_ac decay canon_z baritone_aa coupled_z resync arrival voicing_ab mono_z echo_ak sources_ad dictionary_ad rhythms_af voices_ae pulse_ag transposition_ai latent_aj chamber section syllable clock_ar phrasing phrases decoder contour streams collapsed solo_ao solomono_au transfer_aw timing_ax grouping scansion').split()
FIELDS=('part','midi','start','end')
VERSION='4.4.1'
TYPES=('.wav','.mp4','.mov','.m4a','.mp3','.flac','.mkv','.webm','.ogg','.aac','.aiff')
def read(f):
    return json.loads(Path(f).read_text(encoding='utf-8-sig'))
def write(f,o,pretty=False):
    data=(json.dumps(o,allow_nan=False,ensure_ascii=False,indent=2) if pretty else json.dumps(o,allow_nan=False,ensure_ascii=False,separators=(',',':')))
    Path(f).write_bytes((data+'\n').encode('utf-8'))
def sha(f):
    with Path(f).open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def load_audio(src):
    rate,x=wavfile.read(src)
    if x.ndim==1:x=x[:,None]
    if x.ndim!=2 or x.shape[1] not in (1,2) or rate<8000 or len(x)<rate*4:
        raise ValueError('Use a mono or stereo WAV, at least four seconds long, at 8 kHz or higher.')
    info={'sample_rate':int(rate),'channels':int(x.shape[1]),'dtype':str(x.dtype),'duration':len(x)/rate}
    if x.dtype==np.uint8:x=x.astype(float)-128
    if not np.isfinite(x).all() or not np.any(x) or np.max(np.ptp(x.astype(float),axis=0))==0:
        raise ValueError('The input is silent, constant, or contains non-finite samples.')
    if x.dtype!=np.int16 or rate!=48000:
        x=x.astype(float)
        if rate!=48000:
            d=math.gcd(rate,48000);x=resample_poly(x,48000//d,rate//d,axis=0)
        x=np.round(x*31000/max(np.max(np.abs(x)),1e-15)).astype(np.int16)
    peak=max(abs(int(x.min())),abs(int(x.max())))
    if 0<peak<.80*32767:
        info['peak_normalization_gain']=round(31000/peak,8)
        x=np.rint(x.astype(float)*31000/peak).astype(np.int16)
    if x.shape[1]==1:x=np.repeat(x,2,axis=1)
    # Repair destructive polarity cancellation in a stereo downmix.
    if np.std(x.mean(axis=1))<.03*max(np.std(x[:,j]) for j in (0,1)):
        x=np.column_stack([x[:,0],np.clip(-x[:,1].astype('i'),-32768,32767).astype('i2')])
        info['right_polarity_inverted']=True
    return x,info
def events(notes,duration):
    clean=[]
    for n in notes:
        part=n['part'];m=n['midi'];a=float(n['start']);b=float(n['end'])
        if (not math.isfinite(a+b) or not isinstance(m,int) or not 0<=m<=127 or
            part not in ('S','S2','A','T','B','V') or a>=b):
            raise ValueError('Invalid event '+str(n))
        a=max(0,round(a,5));b=min(round(duration,5),round(b,5))
        if b>a:clean.append(dict(part=part,midi=m,start=a,end=b))
    return sorted(clean,key=lambda n:n['start'])
def export(dest,outputs,audio_info,root):
    d={}
    for name,f in outputs.items():
        ns=events(read(root/(f+'.json')),audio_info['duration'])
        d[name]=ns
        with (dest/(f+'.csv')).open('w',encoding='utf-8',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=FIELDS)
            writer.writeheader();writer.writerows(ns)
    write(dest/'predictions.json',d)
    return d
def swap_for_analysis(x):
    """Choose an invariant microphone order. Playback retains its actual direction."""
    left,right=(int(np.sum(np.square(q,dtype=np.int64),dtype=np.int64)) for q in x.T)
    if left!=right:return left<right
    # Exact tie: the first different sample gives a deterministic tie-breaker.
    for i in range(0,len(x),480000):
        u=x[i:i+480000]
        k=np.flatnonzero(u[:,0]!=u[:,1])
        if k.size:return bool(u[k[0],0]<u[k[0],1])
    return False

def run(src,dest,cache=False,view=True):
    src=Path(src).resolve();dest=Path(dest).resolve()
    if dest.exists():raise FileExistsError('Choose a new output folder. This folder already exists: '+str(dest))
    if src.suffix.lower() not in TYPES:
        raise ValueError('Choose a local WAV file, audio or video recording.')
    if not src.is_file():raise FileNotFoundError('Input does not exist: '+str(src))
    start=time.time()
    if src.suffix.lower()=='.wav':x,info=load_audio(src)
    else:
        decoder=shutil.which('ffmpeg')
        if not decoder:raise ValueError('Use a mono or stereo PCM WAV, or install FFmpeg and put ffmpeg on PATH for compressed media.')
        with tempfile.TemporaryDirectory(prefix='choir-audio-') as decoder_tmp:
            audio_path=Path(decoder_tmp)/'decoded.wav'
            # Only the first local audio stream. Never evaluate filenames in a shell.
            subprocess.run([decoder,'-nostdin','-v','error','-protocol_whitelist','file',
                            '-i',str(src),'-map','0:a:0','-vn','-c:a','pcm_s16le',
                            '-ar','48000',str(audio_path)],check=True)
            x,info=load_audio(audio_path)
            info['decoder']='ffmpeg'
    files=[ENGINE/(s+'.py') for s in STAGES]+[ENGINE/k for k in WEIGHTS]+[ENGINE/(s+'.py') for s in SUPPORT]
    if not all(f.is_file() for f in files):raise FileNotFoundError('Missing engine files: '+str([f.name for f in files if not f.is_file()]))
    dest.mkdir(parents=True,exist_ok=False)
    print(f'Analyzing {src.name}  |  {info["duration"]:.2f} seconds  |  {info["channels"]} channel(s)',flush=True)
    manifest=dict(version=VERSION,recording=src.name,input_sha256=sha(src),audio=info,
                  utc_start=datetime.now(timezone.utc).isoformat(),python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),
                  code={f.name:sha(f) for f in files+[Path(__file__)]},steps=[])
    with tempfile.TemporaryDirectory(prefix='choirlab-') as td:
        root=Path(td)
        if cache:
            root=dest/'cache';root.mkdir()
        for f in files:shutil.copy2(f,root/f.name)
        swap=swap_for_analysis(x)
        sound=root/('original.wav' if swap else 'choir.wav')
        wavfile.write(sound,48000,x)
        manifest['analysis_wav_sha256']=sha(sound)
        manifest['channel_order']='RL' if swap else 'LR'
        if swap:wavfile.write(root/'choir.wav',48000,x[:,::-1])
        del x
        manifest['canonical_wav_sha256']=sha(root/'choir.wav')
        env={**os.environ,'PYTHONIOENCODING':'utf-8','PYTHONHASHSEED':'0','PYTHONDONTWRITEBYTECODE':'1'}
        with (dest/'analysis.log').open('w',encoding='utf-8') as log:
            with subprocess.Popen([sys.executable,'-s','-u','worker.py',*STAGES],cwd=root,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace') as proc:
                for line in proc.stdout:
                    log.write(line)
                    if line.startswith('-- '):
                        print(line.strip(),end=' ',flush=True);log.flush()
                    if line.startswith('@elapsed '):
                        _,step,duration=line.split()
                        print(duration+'s',flush=True)
                        manifest['steps'].append(dict(stage=step,elapsed=float(duration)))
                rc=proc.wait();log.flush()
                if rc:
                    error=(dest/'analysis.log').read_text(encoding='utf-8',errors='replace')[-1450:]
                    raise RuntimeError(f'Analysis stopped. See {dest/"analysis.log"}\n{error}')
                if [d['stage'] for d in manifest['steps']]!=STAGES:raise RuntimeError('Incomplete analysis')
        order=OUTPUTS.copy();descriptions=METHODS.copy()
        if (root/'layers.json').exists():
            order.pop('Refined');descriptions.pop('Refined')
            alternatives={
               'pre_mix':('Without separation','The earlier continuous-voice estimate, before separating instruments, choir and lead.'),
               'backing':('Voice separation','Infer direct lead and ensemble with phase, panning and repeating instrumental timbres.'),
               'articulation':('Syllables','Revisit short syllables using pitch-specific attacks and an independent rhythmic pulse.'),
               'separated':('Acoustic model','Classify pitches by harmonic motion and stereo coherence. Favor sustained notes.'),
               'pulse_only':('First grid','Earlier joint chord and pulse estimate. Uses stereo separation and vocal activity.'),
               'contours':('Lead tracking','Track the foreground singer by harmonic motion and spectrum, keeping the earlier ensemble pitches.'),
               'intervals':('Phrase unisons','Test the quieter pitch against a sustained unison. Require local support for pitch evidence from another occurrence.'),
               'early44':('Short sequences','Earlier estimate using only one stereo direction in the pitch classifier.'),
               'grid_recall':('Quick changes','Track short chord events and permit more reattacks when new evidence appears.'),
               'mono_unison':('Mono harmony','Harmonic and rhythmic ensemble estimate before assigning a possible lead.'),
               'attacks_dense':('More syllables','Estimate harmony for each rhythmic unit. Use the more sensitive threshold for repeating syllables.')}
            for variant in read(root/'layers.json'):
                label,desc=alternatives[variant];order[label]=variant;descriptions[label]=desc
            order['Refined']='refined'
            descriptions['Refined']='Estimate harmony and syllables jointly from short sequences. Separate recurring instruments by harmonic motion, then combine voice range, timbre and the recorded pulse. Mono recordings use a separate phase-based lead estimator.'
        prediction=export(dest,order,info,root)
        manifest['methods']=descriptions
        manifest['events']={k:len(v) for k,v in prediction.items()}
        manifest['recommended']=list(prediction)[-1]
        manifest['predictions_sha256']=sha(dest/'predictions.json')
        manifest['seconds_to_freeze']=round(time.time()-start,2)
        shutil.copyfile(root/'pulse.json',dest/'pulse.json')
        shutil.copyfile(root/'decisions.json',dest/'decisions.json')
        manifest['exports']={f.name:sha(f) for f in sorted(dest.glob('*.csv'))+[dest/'pulse.json',dest/'decisions.json']}
        write(dest/'manifest.json',manifest,True)
        print('Frozen',manifest['predictions_sha256'],flush=True)
        if view:
            from render import render
            render(dest,root,manifest,prediction)
    print(f'Done in {time.time()-start:.1f}s   {dest}',flush=True)
    return manifest
def main():
    parser=argparse.ArgumentParser(description='Analyze a locally supplied choral recording. Writes a NEW run directory.')
    parser.add_argument('wav',nargs='?',type=Path)
    parser.add_argument('target',nargs='?',type=Path)
    parser.add_argument('--cache',action='store_true',help='Keep intermediate audio and analysis files')
    parser.add_argument('--no-view',action='store_true',help='Skip the interactive local review player')
    args=parser.parse_args()
    interactive=not args.wav
    if interactive:
        import tkinter as tk
        from tkinter.filedialog import askopenfilename,askdirectory
        w=tk.Tk();w.withdraw()
        chosen=askopenfilename(title='Choose a local choir recording',filetypes=[('Audio or video','*.wav *.mp4 *.mp3 *.m4a *.mov *.flac *.webm *.mkv *.ogg *.aac *.aiff'),('WAV audio','*.wav')])
        if not chosen:return
        args.wav=Path(chosen)
        path=askdirectory(title='Save a new analysis folder inside this directory')
        if not path:return
        args.target=Path(path)/(args.wav.stem[:66]+' analysis '+datetime.now().strftime('%Y%m%d-%H%M%S'))
        w.destroy()
    if args.target is None:args.target=args.wav.with_name(args.wav.stem+' analysis')
    run(args.wav,args.target,args.cache,not args.no_view)
    if interactive and not args.no_view:
        import webbrowser
        webbrowser.open((args.target/'Review.html').resolve().as_uri())
if __name__=='__main__':
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit('Analysis stopped. '+str(error))
