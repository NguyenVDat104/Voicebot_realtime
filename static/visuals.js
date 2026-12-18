import {$,node,download} from './ui.js'

const definitions={
  stt_ms:'Nhận dạng giọng nói',llm_first_ms:'n8n đến chữ đầu',llm_ms:'n8n đến hết chữ',
  tts_ms:'TTS đến byte đầu',total_ms:'Máy chủ đến byte đầu',
  send:'Gửi chữ → phát',release:'Nhả Space → phát',turn_start:'Nhận mã lượt → phát'
}
const n=v=>Number.isFinite(v)?Number(v.toFixed(1)):'—'
function table(headers,rows) {
  const outer=node('div',null,'scroll'), t=node('table')
  const head=t.createTHead().insertRow()
  for(const label of headers)head.append(node('th',label))
  const body=t.createTBody()
  for(const row of rows){
    const tr=body.insertRow()
    for(const cell of row) tr.insertCell().textContent=cell
  }
  outer.append(t)
  return outer
}
export class Metrics {
  constructor(){
    this.reset()
    $('analyticsResetBtn').onclick=()=>this.reset()
    $('exportMetrics').onclick=()=>download('voicebot-metrics.json',JSON.stringify({
      version:2,unit:'ms',definitions,conditions:'Trình duyệt đo đến playing. Máy chủ đo bằng perf_counter. Không bao gồm thời gian chờ VAD trước khi chốt câu.',
      interruptions:{vad_barge_ms:'Âm thanh từ cửa sổ có giọng đầu tới lúc VAD xác nhận chen ngang',stop_ms:'Thời gian thực thi dừng trình phát trong trình duyệt'},
      samples:this.items},null,2))
  }
  reset(){this.items=[];this.render()}
  add(turn,status) {
    if(!['voice','text'].includes(turn.kind)) return
    const item={kind:turn.kind,status,origin:turn.origin,[turn.origin]:turn.playMs}
    if(Number.isFinite(turn.bargeMs))item.vad_barge_ms=turn.bargeMs
    if(Number.isFinite(turn.stopMs))item.stop_ms=turn.stopMs
    for(const k of [...Object.keys(definitions),'stt_start_ms','tts_start_ms','llm_start_ms']){
      if(Number.isFinite(turn.metrics?.[k]))item[k]=n(turn.metrics[k])
    }
    this.items.push(item)
    if(this.items.length>500)this.items.shift()
    if(!$('analytics').hidden)this.render()
  }
  render(){
    const panel=$('analysis'), good=this.items.filter(i=>i.status==='complete')
    panel.replaceChildren()
    if(!this.items.length){panel.append(node('h2','Chưa có dữ liệu'));return}
    const errors=this.items.filter(i=>i.status==='error').length
    panel.append(node('h2',this.items.length+' lượt · '+good.length+' thành công · '+errors+' lỗi · '+(this.items.length-good.length-errors)+' bị ngắt'))
    const rows=Object.entries(definitions).map(([key,label])=>{
      const a=good.map(i=>i[key]).filter(Number.isFinite).sort((x,y)=>x-y)
      const p=q=>a[Math.ceil(q*a.length)-1]
      return [label,a.length,n(a.reduce((x,y)=>x+y,0)/a.length),n(a[0]),n(a.at(-1)),a.length>=2?n(p(.5)):'—',a.length>=20?n(p(.95)):'—']
    })
    panel.append(table(['Thời gian (ms)','Mẫu','Trung bình','Min','Max','p50','p95'],rows))
    panel.append(node('p','p50 từ 2 mẫu, p95 từ 20 mẫu. Dấu gạch ngang là thiếu mẫu hoặc không áp dụng.'))
    panel.append(node('h2','Xu hướng đến byte đầu trên máy chủ (ms)'))
    const recent=this.items.slice(-24)
    const trend=node('div',null,'trend')
    trend.setAttribute('aria-hidden','true')
    const max=Math.max(1,...recent.map(i=>i.total_ms||0))
    recent.forEach(i=>{
      const bar=node('i')
      bar.style.height=(i.total_ms||0)/max*100+'%'
      bar.title=n(i.total_ms)+' ms'
      trend.append(bar)
    })
    panel.append(trend,node('h2','Các bước của lượt gần nhất có số đo'))
    const last=this.items.findLast(i=>i.total_ms!=null)
    if(last){
      const end=Math.max(last.total_ms,last.llm_start_ms+last.llm_ms,1)
      for(const [name,start,d] of [['STT',last.stt_start_ms,last.stt_ms],['n8n',last.llm_start_ms,last.llm_ms],['TTS đến byte đầu',last.tts_start_ms,last.tts_ms]]) {
        if(!Number.isFinite(d))continue
        const track=node('div',null,'track'),bar=node('i')
        bar.style.marginLeft=start/end*100+'%'
        bar.style.width=d/end*100+'%'
        track.append(bar)
        panel.append(node('small',name+' · '+n(start)+' – '+n(start+d)+' ms'),track)
      }
    } else panel.append(node('p','Chưa có dữ liệu'))
    panel.append(node('p','Mốc 0 của máy chủ là lúc bắt đầu xử lý lượt. Các bước có thể chạy song song. Trình duyệt đo tới sự kiện playing, chưa đo âm thực tế ở loa.'))
    panel.append(node('p','Phát hiện chen ngang đo trên mẫu thu. Dừng phát đo thời gian trình duyệt xử lý lệnh dừng, chưa bao gồm độ trễ của loa.'))
    panel.append(table(['Lượt','Kết quả','STT','n8n đầu','n8n hết','TTS','Tổng máy chủ','Bắt đầu đo','Phát (ms)','Phát hiện chen ngang','Dừng phát'],
      this.items.map((i,j)=>[j+1,({complete:'Hoàn tất',error:'Lỗi',interrupted:'Đã ngắt'})[i.status],
        ...['stt_ms','llm_first_ms','llm_ms','tts_ms','total_ms'].map(k=>n(i[k])),definitions[i.origin],n(i[i.origin]),n(i.vad_barge_ms),n(i.stop_ms)])))
  }
}

export function orb(state){
  const canvas=$('audioVisualizer'), ctx=canvas.getContext('2d')
  if(!ctx){canvas.parentElement.classList.add('still');return ()=>{}}
  const motion=matchMedia('(prefers-reduced-motion: reduce)'), buf=new Float32Array(512)
  let frame=0,last=0,level=0
  function draw(time){
    frame=0
    if(document.hidden||$('voicebot').hidden) return
    if(!motion.matches) frame=requestAnimationFrame(draw)
    if(time-last<40&&!motion.matches)return
    last=time
    const {mode,analyser}=state()
    let power=0
    if(analyser&&['listen','play'].includes(mode)){
      analyser.getFloatTimeDomainData(buf)
      for(const a of buf)power+=a*a
    }
    level=.78*level+.22*Math.min(1,Math.sqrt(power/buf.length)*7)
    const t=motion.matches?0:time*.00036, active=mode==='listen'
    const w=canvas.width,h=canvas.height,R=Math.min(w,h)*(.39+.028*level)
    if(R<3)return
    ctx.clearRect(0,0,w,h)
    ctx.save()
    ctx.translate(w/2,h/2)
    ctx.scale(R,R)
    const base=ctx.createRadialGradient(-.28,-.48,.04,0,0,1)
    base.addColorStop(0,'#5563ba');base.addColorStop(.6,'#252663')
    base.addColorStop(.86,'#171b48');base.addColorStop(1,active?'#42acbd':'#5857b9')
    ctx.fillStyle=base;ctx.beginPath();ctx.arc(0,0,1,0,7);ctx.fill()
    ctx.clip()
    ctx.rotate(-.38+Math.sin(t*.72)*.18+(mode==='think'?t*1.6:0))
    ctx.globalCompositeOperation='lighter'
    for(let layer=0;layer<3;layer++){
      const grad=ctx.createLinearGradient(-1,0,1,0)
      grad.addColorStop(0,layer===0?'#62d2ee':'#6956ee')
      grad.addColorStop(.55,layer===1?'#98eaff':'#9476ff')
      grad.addColorStop(1,active?'#41e4f9':'#6884ff')
      ctx.strokeStyle=grad
      for(let i=0;i<=62;i++){
        const v=i/62, phase=t*(.6+.22*layer)+layer*2
        ctx.beginPath()
        ctx.lineWidth=.003+.002*Math.sin(Math.PI*v)
        ctx.globalAlpha=.13+.34*Math.pow(Math.cos(Math.PI*v),4)
        for(let j=0;j<=96;j++){
          const a=j/96*Math.PI,x=Math.cos(a), u=Math.sin(a)
          const y=u*(.44*Math.sin(3*x+phase+v*1.8)+(.36+level*.21)*Math.cos(4*x-phase*.8+v*2)+(v-.5)*.88)
          if(!j) ctx.moveTo(x,y);else ctx.lineTo(x,y)
        }
        ctx.stroke()
      }
      ctx.rotate(1.04)
    }
    ctx.restore()
  }
  function refresh(){
    cancelAnimationFrame(frame)
    frame=0
    if(!document.hidden&&!$('voicebot').hidden)frame=requestAnimationFrame(draw)
  }
  new ResizeObserver(()=>{
    const scale=Math.min(2,window.devicePixelRatio,900/Math.max(1,canvas.clientWidth))
    canvas.width=Math.round(canvas.clientWidth*scale)
    canvas.height=Math.round(canvas.clientHeight*scale)
    refresh()
  }).observe(canvas)
  motion.onchange=refresh
  document.addEventListener('visibilitychange',refresh)
  window.addEventListener('pagehide',()=>cancelAnimationFrame(frame))
  return refresh
}
