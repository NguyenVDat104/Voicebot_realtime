import { strict as assert } from 'node:assert'
import { Resampler } from '../static/media.js'
for (const rate of [44100,48000,16000]) {
  const resampler=new Resampler(rate), n=rate*7
  let out=[]
  for(let i=0;i<n;i+=1024){
    const f=Float32Array.from({length:Math.min(n-i,1024)},(_,j)=>Math.sin(2*Math.PI*400*(i+j)/rate))
    out.push(...resampler.convert(f))
  }
  assert.equal(out.length,7*16000)
  out.forEach((x,i)=>assert.ok(Math.abs(x/32768-Math.sin(2*Math.PI*400*i/16000))<.001))
}
assert.deepEqual([...new Resampler(16000).convert([-1,0,1,0])],[-32768,0,32767,0])
console.log('PCM tests OK: 16/44.1/48 kHz, 7 seconds, phase, zero, amplitude')
