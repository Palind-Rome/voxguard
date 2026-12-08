/** Decode the browser's recording container and write a mono PCM16 WAV. */
export async function recordingToWav(blob: Blob, sampleRate: number, maxSeconds: number): Promise<File> {
  if (!blob.size) throw new Error('The microphone returned an empty recording.');
  const context = new OfflineAudioContext(1, 1, sampleRate);
  const audio = await context.decodeAudioData(await blob.arrayBuffer());
  // Background tabs may deliver the stop timer late. Keep the requested clip length.
  const frames = Math.min(audio.length, Math.floor(maxSeconds * audio.sampleRate));
  if (!frames) throw new Error('The microphone returned no audio samples.');
  const channels = Array.from({ length: audio.numberOfChannels }, (_, i) => audio.getChannelData(i));
  const buffer = new ArrayBuffer(44 + frames * 2);
  const view = new DataView(buffer);
  function text(offset: number, value: string) {
    for (let i = 0; i < value.length; i++) view.setUint8(offset + i, value.charCodeAt(i));
  }
  text(0, 'RIFF');
  view.setUint32(4, 36 + frames * 2, true);
  text(8, 'WAVE');
  text(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, audio.sampleRate, true);
  view.setUint32(28, audio.sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  text(36, 'data');
  view.setUint32(40, frames * 2, true);
  for (let i = 0; i < frames; i++) {
    let sample = 0;
    for (const channel of channels) sample += channel[i];
    sample = Math.max(-1, Math.min(1, sample / channels.length));
    view.setInt16(44 + i * 2, Math.round(sample * (sample < 0 ? 32768 : 32767)), true);
  }
  return new File([buffer], 'microphone.wav', { type: 'audio/wav' });
}
