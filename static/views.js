import {$, node, action, notify, date, storage, download} from './ui.js'

export class Transcript {
  constructor(replay,read) {
    this.el=$('chatContainer')
    this.welcome=$('welcome')
    this.replay=replay
    this.read=read
    this.clips=new Map()
    this.el.onscroll=()=>{if(this.atBottom()) $('latest').hidden=true}
    $('latest').onclick=()=>this.bottom()
  }
  clear() {
    this.el.replaceChildren(this.welcome)
    this.clips.clear()
    $('latest').hidden=true
  }
  atBottom(){return this.el.scrollHeight-this.el.scrollTop-this.el.clientHeight<72}
  bottom(){this.el.scrollTop=this.el.scrollHeight;$('latest').hidden=true}
  scroll(stick){if(stick) this.bottom();else $('latest').hidden=false}
  message(role,text,ms,tid,status,clip,voice=false) {
    const stick=this.atBottom()
    this.welcome.remove()
    const user=role==='user', box=node('article',null,role), content=node('div',text,'text')
    box.dataset.turn=tid
    const meta=node('div',null,'meta')
    const time=node('time',new Date(ms).toLocaleTimeString('vi-VN',{hour:'2-digit',minute:'2-digit'}))
    time.title=date(ms)
    time.dateTime=new Date(ms).toISOString()
    meta.append(node('b',user?'Bạn':'Trợ lý'),time)
    if(clip){
      this.clips.set(tid,clip)
      if(this.clips.size>20){
        const id=this.clips.keys().next().value
        this.clips.delete(id)
        this.el.querySelector('[data-turn="'+id+'"] .replay')?.remove()
      }
    }
    if(user && voice) {
      if(this.clips.has(tid)) {
        const button=action('play','Nghe lại bản ghi',()=>this.replay(this.clips.get(tid)),'Nghe lại')
        button.className='replay'
        meta.append(button)
      }else meta.append(node('span','Bản ghi đã hết hạn'))
    }
    if(!user) meta.append(action('play','Đọc lại câu trả lời',()=>this.read(tid),'Đọc lại'))
    meta.append(action('copy','Sao chép',async()=>{
      try{await navigator.clipboard.writeText(content.textContent);notify('Đã sao chép.')}
      catch{notify('Không sao chép được. Hãy chọn và sao chép văn bản.')}
    }))
    const tag=node('span')
    meta.append(tag)
    box.append(content,meta)
    this.el.append(box)
    const finish=s=>tag.textContent=s==='interrupted'?'Đã ngắt':s==='error'?'Có lỗi':s==='pending'?'Đang xử lý':''
    finish(status)
    this.scroll(stick)
    return {finish,update:value=>{const stick=this.atBottom();content.textContent=value;this.scroll(stick)}}
  }
  show(chat,match) {
    this.clear()
    for(const t of chat.turns) {
      const answered=t.messages.some(m=>m.role==='assistant')
      for(const m of t.messages) {
        const status=m.role==='user'&&answered&&t.status==='error'?'complete':t.status
        this.message(m.role,m.text,m.timestamp,t.turn_id,status,null,t.kind==='voice')
      }
    }
    if(match) this.el.querySelector('[data-turn="'+match+'"]')?.scrollIntoView({block:'center'})
    else this.bottom()
  }
}

const flat=c=>c.turns.flatMap(t=>t.messages)
export function historyList(chats,open) {
  const list=$('historySessionList')
  list.replaceChildren()
  const query=$('historySearchInput').value.toLocaleLowerCase('vi').trim()
  let count=0, day=''
  for(const chat of chats) {
    const messages=flat(chat)
    const match=messages.find(m=>m.text.toLocaleLowerCase('vi').includes(query))
    if(query&&!match || !messages.length) continue
    const heading=new Date(chat.created).toLocaleDateString('vi-VN')
    if(heading!==day) {list.append(node('h2',heading));day=heading}
    const entry=node('button')
    entry.append(node('span',match.text), node('small',date(chat.created)+' · '+messages.length+' tin nhắn'))
    entry.onclick=()=>open(chat.session_id,query?match.id.split(':')[0]:null)
    list.append(entry)
    count++
  }
  $('historyNote').textContent=count+' cuộc trò chuyện. Khả năng nhớ ngữ cảnh phụ thuộc vào n8n.'
}

export function exportChat(chat,json) {
  const name='voicebot-'+chat.session_id
  const {owner,...data}=chat
  if(json) download(name+'.json',JSON.stringify(data,null,2))
  else download(name+'.txt','\uFEFF'+chat.turns.map(t=>t.messages.map(m=>
    date(m.timestamp)+' · '+(m.role==='user'?'Bạn':'Trợ lý')+' ['+t.status+']\n'+m.text
  ).join('\n')).join('\n\n'),'text/plain')
}

const fields=['voice','rate','threshold','silence_duration_ms','stt_mode']
export const pick=s=>Object.fromEntries(fields.map(k=>[k,s[k]]))
export class Preferences {
  constructor() {
    this.form=$('preferences')
    this.f=this.form.elements
    this.dirty=false
    $('endpoint').textContent='WebSocket cùng máy chủ · '+location.host+'/ws/audio'
    this.form.oninput=e=>{
      if(e.target.name==='preset'){
        if(e.target.value==='custom') $('advanced').open=true
        else {
          this.f.threshold.value=e.target.value==='quiet'?.45:.60
          this.f.silence_duration_ms.value=e.target.value==='quiet'?600:700
        }
      }else if(['threshold','silence_duration_ms'].includes(e.target.name)) this.preset()
      this.display()
      this.mark(true)
    }
    this.form.addEventListener('invalid',()=>$('advanced').open=true,true)
  }
  mark(dirty){this.dirty=dirty;$('saved').textContent=dirty?'Chưa lưu':''}
  display(){$('speed').textContent=(1+Number(this.f.rate.value)/100).toFixed(2)+'×'}
  preset(){
    const v=this.value()
    this.f.preset.value=v.threshold===.45&&v.silence_duration_ms===600?'quiet':
      v.threshold===.60&&v.silence_duration_ms===700?'noisy':'custom'
  }
  value(){
    const f=this.f
    return {voice:f.voice.value,rate:(Number(f.rate.value)>=0?'+':'')+f.rate.value+'%',
      threshold:Number(f.threshold.value),silence_duration_ms:Number(f.silence_duration_ms.value),
      stt_mode:f.stt_mode.value, device:f.device.value}
  }
  fill(s){
    for(const key of fields) this.f[key].value=key==='rate'?parseInt(s[key]):s[key]
    this.f.device.value=s.device||''
    this.display()
    this.preset()
    this.mark(false)
  }
  async devices() {
    const select=this.f.device
    try {
      const list=await navigator.mediaDevices.enumerateDevices()
      const id=select.value
      select.replaceChildren(new Option('Mặc định của máy',''))
      for(const d of list.filter(d=>d.kind==='audioinput' && d.deviceId))
        select.add(new Option(d.label||'Mic '+select.length,d.deviceId))
      select.value=id||this.device||''
      if(!select.value) select.selectedIndex=0
    }catch{notify('Trình duyệt không cung cấp danh sách mic.')}
  }
  load(uid,defaults) {
    this.key='vb.settings.'+uid
    this.defaults=defaults
    const s=storage(this.key)
    this.saved=s && fields.every(k=>typeof s[k]===typeof defaults[k])?s:null
    this.device=this.saved?.device||''
    this.fill(this.saved||defaults)
  }
  save(s,device){
    this.device=device
    this.saved={...pick(s),device}
    this.fill(this.saved)
    $('saved').textContent=storage(this.key,this.saved)?'Đã lưu và áp dụng':'Đã áp dụng, chưa lưu được trên máy'
  }
}
