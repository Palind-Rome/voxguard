import { useEffect, useRef, useState } from 'react';
import { recordingToWav } from './recording';
import { GlassButton } from './vendor/liquid-glass/glass-button';

type Phase = 'idle' | 'permission' | 'recording' | 'encoding';

async function capture(stream: MediaStream, seconds: number, signal: AbortSignal): Promise<Blob> {
  const mimeType = ['audio/webm;codecs=opus', 'audio/ogg;codecs=opus', 'audio/mp4']
    .find(type => MediaRecorder.isTypeSupported(type));
  const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
  const chunks: Blob[] = [];
  let timer = 0;
  const track = stream.getAudioTracks()[0];
  const cancel = () => {
    if (recorder.state !== 'inactive') recorder.stop();
  };
  try {
    return await new Promise<Blob>((resolve, reject) => {
      recorder.ondataavailable = event => {
        if (event.data.size) chunks.push(event.data);
      };
      recorder.onstop = () => resolve(new Blob(chunks, { type: recorder.mimeType }));
      recorder.onerror = () => reject(new Error('Recording failed. Please try again.'));
      track.onended = () => reject(new Error('The microphone disconnected during recording.'));
      recorder.start();
      signal.addEventListener('abort', cancel, { once: true });
      timer = window.setTimeout(cancel, seconds * 1000);
    });
  } finally {
    clearTimeout(timer);
    signal.removeEventListener('abort', cancel);
    recorder.onstop = recorder.ondataavailable = recorder.onerror = null;
    track.onended = null;
    cancel();
  }
}

function microphoneError(error: unknown): string {
  if (error instanceof DOMException) {
    if (error.name === 'NotAllowedError' || error.name === 'SecurityError') {
      return 'Microphone access was denied. Allow microphone access in your browser to record.';
    }
    if (error.name === 'NotFoundError') return 'No microphone was found. Connect a microphone and try again.';
    if (error.name === 'NotReadableError') return 'The microphone is unavailable. Check the input device and try again.';
    return 'The browser could not record or decode the audio. Try uploading a file.';
  }
  return error instanceof Error ? error.message : 'The recording could not be completed.';
}

interface MicrophoneProps {
  onRecorded: (file: File) => void;
  disabled?: boolean;
}

export function Microphone({ onRecorded, disabled = false }: MicrophoneProps) {
  const [seconds, setSeconds] = useState(4);
  const [phase, setPhase] = useState<Phase>('idle');
  const [error, setError] = useState('');
  const active = useRef<AbortController | null>(null);

  useEffect(() => () => {
    active.current?.abort();
    active.current = null;
  }, []);

  function cancel() {
    active.current?.abort();
    active.current = null;
    setPhase('idle');
  }

  async function record() {
    if (active.current || disabled) return;
    setError('');
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined'
        || typeof OfflineAudioContext === 'undefined') {
      setError('Recording requires a supported browser on HTTPS or localhost. You can also upload an audio file.');
      return;
    }
    const session = new AbortController();
    active.current = session;
    setPhase('permission');
    let stream: MediaStream | undefined;
    const release = () => stream?.getTracks().forEach(track => track.stop());
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      });
      if (session.signal.aborted) return;
      const rate = stream.getAudioTracks()[0].getSettings().sampleRate || 48_000;
      setPhase('recording');
      const blob = await capture(stream, seconds, session.signal);
      release();
      if (session.signal.aborted) return;
      setPhase('encoding');
      const wav = await recordingToWav(blob, rate, seconds);
      if (!session.signal.aborted) onRecorded(wav);
    } catch (cause) {
      if (!session.signal.aborted) setError(microphoneError(cause));
    } finally {
      release();
      if (active.current === session) {
        active.current = null;
        setPhase('idle');
      }
    }
  }

  return (
    <div className="mic-controls">
      <label className="mic-duration">
        Duration
        <select value={seconds} onChange={event => setSeconds(Number(event.target.value))}
          disabled={disabled || phase !== 'idle'}>
          {[4, 6, 8].map(value => <option key={value} value={value}>{value} seconds</option>)}
        </select>
      </label>
      {phase === 'idle' ? (
        <GlassButton className="mic-record" material="tinted" disabled={disabled}
          onClick={() => { void record(); }}>Record audio</GlassButton>
      ) : (
        <button type="button" className="mic-cancel" onClick={cancel}>Cancel recording</button>
      )}
      {phase !== 'idle' && (
        <span className="mic-status" role="status">
          {phase === 'permission' ? 'Waiting for microphone access…' :
            phase === 'recording' ? `Recording for ${seconds} seconds…` : 'Preparing WAV…'}
        </span>
      )}
      {error && <p className="mic-error" role="alert">{error}</p>}
    </div>
  );
}

export default Microphone;
