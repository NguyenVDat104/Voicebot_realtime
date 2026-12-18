// Keep sample phase and the boundary sample across ScriptProcessor blocks.
export class Resampler {
  constructor(rate) {
    this.rate=rate
    this.samples=this.next=this.previous=0
  }
  convert(input) {
    const result=new Int16Array(Math.ceil((input.length+1)*16000/this.rate)+1)
    let count=0
    for(const x of input) {
      const time=this.samples++*16000
      while(this.next<=time) {
        const sample=x+(this.previous-x)*((time-this.next)/16000)
        result[count++]=Math.round(Math.min(1,Math.max(-1,sample))*(sample<0?32768:32767))
        this.next+=this.rate
      }
      this.previous=x
    }
    return result.slice(0,count)
  }
}

function wav(samples) {
  const header=new DataView(new ArrayBuffer(44))
  function string(pos,data){for(const c of data) header.setUint8(pos++,c.charCodeAt(0))}
  string(0,'RIFF'); string(8,'WAVEfmt '); string(36,'data')
  for(const [pos,n] of [[4,36+samples.byteLength],[16,16],[24,16000],[28,32000],[40,samples.byteLength]])
    header.setUint32(pos,n,true)
  for(const [pos,n] of [[20,1],[22,1],[32,2],[34,16]]) header.setUint16(pos,n,true)
  return new Blob([header.buffer,samples],{type:'audio/wav'})
}

export class Capture {
  constructor(onData, lost) {
    this.onData=onData
    this.lost=lost
    this.generation=0
    this.buffers=new Map()
  }
  async open(device) {
    const gen=++this.generation
    if(!navigator.mediaDevices?.getUserMedia) throw new DOMException('','NotSupportedError')
    const stream=await navigator.mediaDevices.getUserMedia({audio:{
      deviceId:device?{exact:device}:undefined,channelCount:1,echoCancellation:true,
      noiseSuppression:true,autoGainControl:true}})
    if(gen!==this.generation){stream.getTracks().forEach(t=>t.stop());return}
    this.stream=stream
    const track=stream.getAudioTracks()[0]
    track.onended=()=>{if(gen===this.generation) this.lost()}
    const context=this.context=new AudioContext()
    if(context.state==='suspended') await context.resume()
    if(gen!==this.generation) return
    const source=context.createMediaStreamSource(stream)
    this.analyser=context.createAnalyser()
    this.analyser.fftSize=512
    source.connect(this.analyser)
    const high=context.createBiquadFilter()
    high.type='highpass'; high.frequency.value=85
    source.connect(high)
    let input=high
    if(context.sampleRate>16000) {
      // Cascaded low-pass sections before decimation.
      for(const q of [.5412,1.3066]){
        const low=context.createBiquadFilter()
        low.type='lowpass'; low.frequency.value=7500; low.Q.value=20*Math.log10(q)
        input.connect(low)
        input=low
      }
    }
    const convert=new Resampler(context.sampleRate)
    this.processor=context.createScriptProcessor(1024,1,1)
    const id=this.id=crypto.randomUUID()
    this.buffers.set(id,{chunks:[],length:0})
    if(this.buffers.size>2) this.buffers.delete(this.buffers.keys().next().value)
    this.processor.onaudioprocess=e=>{
      if(gen!==this.generation) return
      const pcm=convert.convert(e.inputBuffer.getChannelData(0))
      if(this.onData(pcm)){
        const b=this.buffers.get(id)
        b.chunks.push([b.length,pcm])
        b.length+=pcm.length
        while(b.length-b.chunks[0][0]>16000*36) b.chunks.shift()
      }
      this.drain?.()
    }
    input.connect(this.processor)
    this.processor.connect(context.destination)
    return id
  }
  lastBlock(){
    return new Promise(resolve=>{
      const timer=setTimeout(()=>this.drain?.(),110)
      this.drain=()=>{clearTimeout(timer);this.drain=null;resolve()}
    })
  }
  clip(id,span) {
    const b=this.buffers.get(id)
    if(!b?.chunks.length||!span) return
    const [start,end]=span
    if(start<b.chunks[0][0]||end>b.length||start>=end) return
    const result=new Int16Array(end-start)
    for(const [pos,a] of b.chunks){
      const i=Math.max(start,pos), j=Math.min(end,pos+a.length)
      if(i<j) result.set(a.subarray(i-pos,j-pos),i-start)
    }
    return wav(result)
  }
  stop() {
    ++this.generation
    this.drain?.()
    this.stream?.getTracks().forEach(t=>{t.onended=null;t.stop()})
    if(this.processor){this.processor.onaudioprocess=null;this.processor.disconnect()}
    this.context?.close().catch(()=>{})
    this.context=this.processor=this.stream=this.analyser=null
  }
}

// A single playback path for TTS, previews and recorded speech. Blob URLs live for one play.
export class Player {
  constructor(){this.muted=false}
  unlock() {
    try {
      this.context??=new AudioContext()
      this.context.resume().catch(()=>{})
    }catch{}
  }
  stop(close=false) {
    const audio=this.audio
    this.audio=null
    if(audio){
      audio.onended=audio.onerror=audio.onplaying=null
      audio.pause()
      URL.revokeObjectURL(audio.src)
      audio.removeAttribute('src')
      audio.load()
    }
    this.source?.disconnect()
    this.analyser?.disconnect()
    this.source=this.analyser=null
    if(close){this.context?.close().catch(()=>{});this.context=null}
  }
  play(blob, start, done, isUser=false) {
    this.stop()
    const audio=this.audio=new Audio(URL.createObjectURL(blob))
    audio.muted=!isUser&&this.muted
    if(this.context?.state==='running') {
      this.source=this.context.createMediaElementSource(audio)
      this.analyser=this.context.createAnalyser()
      this.analyser.fftSize=512
      this.source.connect(this.analyser)
      this.analyser.connect(this.context.destination)
    }
    const finish=err=>{
      if(this.audio!==audio) return
      this.stop()
      done(err)
    }
    audio.onplaying=()=>{if(this.audio===audio)start()}
    audio.onended=()=>finish()
    audio.onerror=()=>finish(true)
    audio.play().catch(()=>finish(true))
  }
}
