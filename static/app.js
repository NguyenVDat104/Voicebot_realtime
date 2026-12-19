import {$,icon,ask,notify,hideNotice,storage,wireLayout} from './ui.js'
import {Transcript,Preferences,historyList,exportChat,pick} from './views.js'
import {Capture,Player} from './media.js'
import {Metrics,orb} from './visuals.js'

const errors={
  NotAllowedError:'Quyền mic bị từ chối. Hãy cho phép mic trong trình duyệt.',
  NotReadableError:'Mic đang bận. Hãy đóng ứng dụng dùng mic.',
  NotFoundError:'Không tìm thấy mic.', OverconstrainedError:'Mic đã chọn không còn khả dụng.',
  NotSupportedError:'Mic cần HTTPS hoặc localhost.', no_speech:'Chưa nhận ra lời. Hãy nói lại gần mic hơn.',
  stt:'Không nhận dạng được giọng nói. Hãy thử gõ chữ.',stt_unavailable:'Không có mô hình nhận dạng. Hãy dùng bàn phím.',
  n8n:'Chưa nhận được câu trả lời từ n8n. Hãy thử lại.', timeout:'Máy chủ phản hồi quá lâu.',
  session_denied:'Cuộc trò chuyện không còn khả dụng.', storage:'Không lưu được lượt trò chuyện.',
  invalid:'Dữ liệu hoặc cài đặt không hợp lệ.', rate_limit:'Quá nhiều yêu cầu. Hãy chờ một phút.'
}
const now=()=>performance.now()
const key=()=>crypto.randomUUID()
const open=ws=>ws?.readyState===WebSocket.OPEN

class VoicebotClient {
  constructor() {
    this.epoch=0
    this.cancelledRequests=new Map()
    this.authEpoch=0
    this.attempt=0
    this.player=new Player()
    this.mic=new Capture(pcm=>this.sendAudio(pcm),()=>this.micError({name:'NotFoundError'}))
    this.prefs=new Preferences()
    this.metrics=new Metrics()
    this.transcript=new Transcript(clip=>this.replay(clip),id=>this.request('read_again',{source:id}))
    this.tab=wireLayout(id=>{
      if(id==='history') this.history()
      if(id==='settings') this.prefs.devices()
      if(id==='analytics') this.metrics.render()
      this.release()
      this.draw?.()
    })
    this.draw=orb(()=>({mode:this.mode,analyser:this.playing?this.player.analyser:this.mic.analyser}))
    this.bind()
    this.render()
    this.restore()
  }
  async api(path,method='GET',body) {
    const stamp=this.authEpoch
    const headers={'Content-Type':'application/json'}
    if(this.user) headers['X-Owner']=this.user.id
    let r
    try {r=await fetch('/api/'+path,{method,headers,body:JSON.stringify(body),signal:AbortSignal.timeout(10000)})}
    catch {throw Error('Không kết nối được máy chủ. Kiểm tra mạng rồi thử lại.')}
    if(stamp!==this.authEpoch) throw Error('Tài khoản đã thay đổi.')
    const data=await r.json().catch(()=>null)
    if(!r.ok||!data) {
      if(r.status===401 && this.user) this.resetAccount()
      const error=Error(data?.detail||'Máy chủ không phản hồi đúng định dạng.')
      error.status=r.status
      throw error
    }
    return data
  }
  async restore(){
    try{const {user}=await this.api('auth/me');await this.signedIn(user)}
    catch(e){if(e.status!==401) notify(e.message,'Thử lại',()=>this.restore())}
  }
  async authenticate(method) {
    const form=$('authLoginForm')
    if(this.signing) return
    this.signing=true
    $('authError').textContent=''
    const fields=Object.fromEntries(new FormData(form))
    fields.remember=form.elements.remember.checked
    try{
      const {user}=await this.api('auth/'+method,'POST',fields)
      $('loginModal').close()
      form.reset()
      await this.signedIn(user)
      this.channel?.postMessage('changed')
    }catch(e){$('authError').textContent=e.message}
    finally{this.signing=false}
  }
  async signedIn(user) {
    const draft=this.user?'':$('textPromptInput').value
    this.resetAccount()
    $('textPromptInput').value=draft
    this.user=user
    $('account').textContent=user.name
    icon($('account'),'user',user.name)
    $('account').disabled=true
    $('logout').hidden=false
    this.expiry=setTimeout(()=>{this.resetAccount();notify('Phiên đã hết hạn. Hãy đăng nhập lại.')},
      Math.max(0,user.remaining_seconds*1000))
    const uid=user.id
    try {
      const config=await this.api('settings')
      if(this.user?.id!==uid) return
      this.prefs.load(uid,config)
      const sid=storage('vb.sid.'+uid,undefined,true)
      if(typeof sid==='string'&&/^[a-f0-9]{32}$/.test(sid)) await this.select(sid)
    }catch(e){notify(e.message)}
    this.render()
  }
  resetAccount() {
    this.authEpoch++
    this.end()
    clearTimeout(this.expiry)
    this.user=this.sid=null
    this.player.muted=false
    this.releaseMark=null
    this.chats=[]
    this.transcript.clear()
    this.metrics.reset()
    this.prefs.form.reset()
    this.prefs.saved=this.prefs.device=this.prefs.defaults=null
    this.prefs.mark(false)
    this.prefs.display()
    $('textPromptInput').value=$('historySearchInput').value=''
    $('historySessionList').replaceChildren()
    $('historyNote').textContent=''
    $('logout').hidden=true
    $('account').textContent='Đăng nhập'
    icon($('account'),'user','Đăng nhập')
    $('account').disabled=false
    $('actions').hidden=true
    $('tools').setAttribute('aria-expanded',false)
    $('confirmBox').close()
    this.tab('voicebot')
    this.render()
  }
  async logout(){
    const guest=this.user?.role==='guest', pref=this.prefs.key, uid=this.user?.id
    this.end()
    try {
      await this.api('auth/logout','POST')
      if(guest){storage(pref,null);storage('vb.sid.'+uid,null,true)}
      this.resetAccount()
      this.channel?.postMessage('changed')
    }catch(e){notify('Chưa thu hồi được phiên. '+e.message,'Thử lại',()=>this.logout())}
  }
  requireUser() {
    if(this.user) return true
    $('authError').textContent=''
    $('loginModal').showModal()
    return false
  }
  render(){
    const t=this.turn, recording=!!this.recording
    const [mode,label]=this.playing?['play','Đang phát']:
      this.opening?['wait','Đang kết nối…']:this.getting?['wait','Đang mở mic…']:
      this.retryTimer?['wait','Đang kết nối lại…']:
      t?.stage==='processing'?['think','Đang nhận diện…']:
      t?.stage==='synthesizing'?['think','Đang tạo giọng nói…']:
      this.pending?['wait','Đang gửi…']:
      t?['think','Đang suy nghĩ…']:
      recording?['listen',this.voicing?'Đang nhận giọng':'Đang nghe']:
      ['idle','Bắt đầu trò chuyện']
    this.mode=mode
    $('indicatorText').textContent=label
    $('micHint').textContent=recording?'Nhấn nút mic để tạm dừng':this.playing?'Nhấn Esc để ngắt':'Bật mic hoặc giữ phím Space để nói'
    document.body.classList.toggle('recording',recording)
    $('recordLight').hidden=!recording
    $('composer').setAttribute('aria-busy',!!(this.pending?.text||this.submitting))
    $('mainMicBtn').setAttribute('aria-pressed',recording)
    icon($('mainMicBtn'),recording?'micOff':'mic',recording?'Tạm tắt mic':'Bật mic')
    $('interrupt').disabled=!(t||this.pending||this.playing||this.submitting||this.player.audio)
    $('mute').setAttribute('aria-pressed',this.player.muted)
    icon($('mute'),this.player.muted?'silent':'audio',this.player.muted?'Bật tiếng trợ lý':'Tắt tiếng trợ lý')
    $('preview').disabled=!!(recording||this.playing||t||this.pending||this.getting)
    this.draw?.()
  }
  send(data){
    if(!open(this.ws)) return false
    try {this.ws.send(JSON.stringify(data)); return true}catch{return false}
  }
  setSid(sid){
    this.sid=sid
    storage('vb.sid.'+this.user.id,sid,true)
  }
  connect(){
    if(this.opening) return this.opening
    if(open(this.ws)) return Promise.resolve()
    if(!this.user) return Promise.reject(Error('Cần đăng nhập.'))
    clearTimeout(this.retryTimer);this.retryTimer=null
    const url=new URL('/ws/audio',location.href)
    url.protocol=location.protocol==='https:'?'wss:':'ws:'
    url.searchParams.set('v','2')
    url.searchParams.set('owner',this.user.id)
    if(this.sid) url.searchParams.set('session_id',this.sid)
    const ws=this.ws=new WebSocket(url)
    ws.binaryType='arraybuffer'
    this.opening=new Promise((resolve,reject)=>{
      const timer=setTimeout(()=>{fail();ws.close()},12000)
      const fail=()=>{
        clearTimeout(timer)
        reject(Error('Không mở được kết nối.'))
        if(this.ws===ws) this.opening=null
      }
      this.abortOpen=fail
      let ready=false
      ws.onmessage=({data})=>{
        if(ws!==this.ws) return
        if(data instanceof ArrayBuffer) return this.binary(data)
        const m=JSON.parse(data)
        if(m.type==='session_init'){
          this.setSid(m.session_id)
          this.prefs.defaults=pick(m)
          this.send({type:'update_settings',...pick(this.prefs.saved||m)})
        }else if(m.type==='settings_applied'){
          if(!ready){
            ready=true
            clearTimeout(timer)
            this.abortOpen=this.opening=null
            this.attempt=0
            if(!this.prefs.dirty) this.prefs.fill({...pick(m),device:this.prefs.device})
            resolve()
          }else if(m.request_id===this.saveId){
            this.prefs.save(m,this.saveDevice)
            this.saveId=null
          }
          this.render()
        }else if(!ready && m.type==='error' && m.code==='invalid' && this.prefs.saved){
          const local=this.prefs.saved.stt_mode==='local'
          this.prefs.saved=null
          this.send({type:'update_settings',...this.prefs.defaults,...(local?{stt_mode:'local'}:{})})
          notify('Cài đặt cũ không hợp lệ. Đang dùng mặc định.')
        }else this.receive(m)
      }
      ws.onclose=async e=>{
        fail()
        if(ws!==this.ws) return
        this.ws=null
        const retry=this.recording||this.retrying
        this.stopMic()
        this.interrupt(false,'error')
        if(e.code===4401){this.resetAccount();notify('Phiên đã hết hạn.');return}
        if(retry && this.attempt<5) {
          this.retrying=true
          const pause=Math.min(1000*1.8**this.attempt++,8000)
          this.retryTimer=setTimeout(()=>{
            this.retryTimer=null
            this.connect().then(()=>{this.retrying=false;notify('Đã nối lại. Hãy bật mic để tiếp tục.')}).catch(()=>{})
          },pause)
        }else {
          this.retrying=false
          notify(this.attempt>=5?'Đã hết 5 lần thử.':'Kết nối đã đóng.','Thử kết nối lại',()=>this.reconnect())
        }
        this.render()
      }
    })
    this.render()
    return this.opening
  }
  async reconnect(){
    if(!this.requireUser()) return
    try{await this.connect();notify('Đã kết nối lại.')}catch{this.restore()}
  }
  end(){
    ++this.epoch
    this.abortOpen?.()
    this.abortOpen=this.opening=null
    clearTimeout(this.retryTimer)
    this.retryTimer=this.retrying=null
    this.attempt=0
    this.stopMic()
    this.interrupt()
    this.cancelledRequests.clear()
    this.player.stop(true)
    this.mic.buffers.clear()
    const ws=this.ws
    this.ws=null
    ws?.close()
    this.saveId=null
    hideNotice()
    this.render()
  }
  async request(type,fields={}) {
    if(!this.requireUser()||this.submitting) return
    if(type==='preview'&&(this.recording||this.turn)) return
    const submission=this.submitting=key()
    const generation=this.epoch
    this.player.unlock()
    try {
      await this.connect()
      if(this.epoch!==generation||this.submitting!==submission) return
      this.submitting=false
      this.interrupt()
      const id=key()
      this.pending={id,start:now(),...fields}
      if(!this.send({type,...fields,request_id:id})) throw Error('send')
      if(type==='user_text') $('textPromptInput').value=''
      this.render()
    }catch{
      if(this.epoch===generation) {
        this.pending=null
        notify('Không gửi được. Bản nháp vẫn còn.','Thử kết nối lại',()=>this.reconnect())
      }
    }finally{if(this.submitting===submission)this.submitting=false;this.render()}
  }
  stopMic(){
    this.micGen=(this.micGen||0)+1
    this.getting=this.hold=this.voicing=this.recording=false
    this.mic.stop()
    if(open(this.ws)) this.send({type:'mic_stop'})
    this.render()
  }
  micError(e){
    this.stopMic()
    if(!this.turn&&!this.pending)this.end()
    notify(errors[e.name]||'Không mở được mic. Hãy kiểm tra kết nối.','Dùng bàn phím',()=>{
      this.tab('voicebot');$('chatMode').click();$('textPromptInput').focus()
    })
  }
  async startMic(hold=false){
    if(this.getting||this.recording||!this.requireUser()) return
    if(this.turn?.kind==='preview'||(!this.turn&&this.player.audio))this.interrupt()
    const gen=this.micGen=(this.micGen||0)+1
    this.hold=hold?'temporary':false
    this.getting=true
    this.player.unlock()
    try{
      await this.connect()
      if(this.micGen!==gen) return
      this.render()
      const id=await this.mic.open(this.prefs.device)
      if(!id||gen!==this.micGen) return
      this.send({type:'mic_start', request_id:id})
      this.getting=false
      this.recording=true
      this.render()
    }catch(e){if(this.micGen===gen) this.micError(e)}
  }
  async release(){
    if(!this.hold) return
    const temporary=this.hold==='temporary', gen=this.micGen, start=now()
    this.hold=false
    if(!this.recording) {this.stopMic();return}
    await this.mic.lastBlock()
    if(gen!==this.micGen) return
    this.releaseMark={id:key(),start}
    this.send({type:'force_utterance_complete',request_id:this.releaseMark.id})
    if(temporary)this.stopMic()
  }
  sendAudio(pcm){
    if(!this.recording||!open(this.ws)) return false
    if(this.ws.bufferedAmount>32000){
      this.stopMic()
      notify('Mạng chậm. Đã tạm dừng mic.','Bật lại',()=>this.startMic())
      return false
    }
    try{this.ws.send(pcm.buffer)}catch{this.stopMic();return false}
    return true
  }
  finish(status) {
    const t=this.turn
    if(t){
      clearTimeout(t.timer)
      t.bot?.update(t.reply)
      t.bot?.finish(status)
      t.user?.finish(status==='error'&&t.bot?'complete':status)
      this.metrics.add(t,status)
    }
    this.turn=null
    this.playing=false
    this.render()
  }
  interrupt(send=true,status='interrupted') {
    this.submitting=false
    const t=this.turn
    if(this.pending){
      if(status==='error'&&this.pending.text&&!$('textPromptInput').value) $('textPromptInput').value=this.pending.text
      if(send&&this.pending.text){
        this.cancelledRequests.set(this.pending.id,this.pending.text)
        if(this.cancelledRequests.size>8)this.cancelledRequests.delete(this.cancelledRequests.keys().next().value)
      }
      this.pending=null
    }
    const started=now(), measured=t&&this.playing&&status==='interrupted'
    this.player.stop()
    if(measured)t.stopMs=now()-started
    if(t&&send)this.send({type:'client_interrupt',turn_id:t.id})
    this.finish(status)
  }
  receive(m) {
    if(m.type==='duration_limit'){this.stopMic();notify('Đã chốt 30 giây. Bật mic để nói tiếp.');return}
    if(m.type==='timeout'){this.end();notify('Kết nối hết hạn do không hoạt động.','Nối lại',()=>this.reconnect());return}
    if(m.type==='vad_activity'){this.voicing=m.is_speaking;this.render();return}
    if(m.type==='no_speech'){this.voicing=false;this.render();notify(errors.no_speech);return}
    if(m.type==='error'&&!m.turn_id){
      if(this.pending&&(!$('textPromptInput').value)&&this.pending.text) $('textPromptInput').value=this.pending.text
      this.pending=null
      if(m.code==='session_denied'){this.end();this.setSid(null);this.transcript.clear()}
      notify(errors[m.code]||'Yêu cầu không hợp lệ.')
      this.render()
      return
    }
    if(m.type==='turn_start'){
      const p=m.kind==='voice'?null:this.pending
      if(m.kind!=='voice'&&(!p||m.request_id!==p.id)){
        this.send({type:'client_interrupt',turn_id:m.turn_id})
        const cancelled=this.cancelledRequests.get(m.request_id)
        if(cancelled)this.transcript.message('user',cancelled,Date.now(),m.turn_id,'interrupted')
        this.cancelledRequests.delete(m.request_id)
        return
      }
      this.player.stop()
      this.finish('interrupted')
      const mark=m.request_id&&m.request_id===this.releaseMark?.id?this.releaseMark:null
      const t=this.turn={id:m.turn_id,kind:m.kind,start:p?.start??mark?.start??now(),
        origin:p?'send':mark?'release':'turn_start',reply:'',queue:[],next:0,
        clip:this.mic.clip(m.capture_id,m.span),stage:m.kind==='voice'?'processing':'thinking'}
      if(p?.text) t.user=this.transcript.message('user',p.text,Date.now(),t.id,'pending')
      if(p) this.pending=null
      this.render()
      return
    }
    const t=this.turn
    if(!t||t.id!==m.turn_id)return
    switch(m.type) {
      case 'user_transcript':
        t.user=this.transcript.message('user',m.text,Date.now(),t.id,'pending',t.clip,true);break
      case 'bot_chunk':
      case 'bot_response':
        t.reply=m.type==='bot_chunk'?t.reply+m.chunk:m.text
        t.bot??=this.transcript.message('assistant',t.reply,Date.now(),t.id,'pending')
        if(!t.timer)t.timer=setTimeout(()=>{t.timer=null;t.bot.update(t.reply)},48)
        break
      case 'status': t.stage=m.status; break
      case 'latency_metrics': t.metrics=m;break
      case 'tts_sentence_start':
        if(t.next===m.sentence_index)t.parts=[]
        break
      case 'tts_sentence_end':
        if(t.next!==m.sentence_index||!t.parts?.length) break
        if(!t.playFailed)t.queue.push(new Blob(t.parts,{type:'audio/mpeg'}))
        t.parts=null
        t.next++
        if(t.queue.length>40){this.interrupt(true,'error');notify('Phản hồi quá dài. Hãy đọc phần chữ.');return}
        this.playNext(t)
        break
      case 'tts_fallback':
        notify(t.kind==='preview'?'Giọng đã chọn tạm thời không khả dụng. Bạn đang nghe giọng dự phòng trên máy.':
          'Đã chuyển sang giọng dự phòng trên máy cho lượt này.')
        break
      case 'tts_error':
        t.parts=null;t.error=true
        if(m.code==='no_text') notify('Câu trả lời không có nội dung để đọc.')
        else if(t.kind==='preview') notify('Chưa tạo được giọng nói. Hãy thử nghe lại.')
        else notify(m.partial?'Giọng đọc bị ngắt. Nhấn Đọc lại để nghe từ đầu.':
          'Chưa tạo được giọng nói. Phần chữ vẫn được giữ, bạn có thể nhấn Đọc lại.')
        break
      case 'tts_all_done':
      case 'tts_stream_end':
        t.done=true; this.playNext(t);break
      case 'interrupt':
        t.bargeMs=m.vad_barge_ms
        this.interrupt(false)
        notify('Đã ngắt phản hồi.')
        break
      case 'error':
        this.interrupt(false,'error')
        notify(errors[m.code]||'Không xử lý được yêu cầu. Hãy thử lại.')
        break
      default:return
    }
    this.render()
  }
  binary(data){
    if(data.byteLength<=23||!this.turn?.parts) return
    const h=new Uint8Array(data,0,19)
    if(h[0]!==86||h[1]!==66||h[2]!==50) return
    const id=Array.from(h.slice(3),v=>v.toString(16).padStart(2,'0')).join('')
    if(this.turn.id===id && new DataView(data).getUint32(19)===this.turn.next)
      this.turn.parts.push(data.slice(23))
  }
  playNext(t) {
    if(this.turn!==t||this.player.audio) return
    if(!t.queue.length) {
      if(t.done){
        this.send({type:'playback_ended',turn_id:t.id,failed:!!t.playFailed})
        this.finish(t.error?'error':'complete')
      }else this.send({type:'playback_paused',turn_id:t.id})
      return
    }
    this.player.play(t.queue.shift(),()=>{
      if(this.turn!==t) return
      t.playMs??=now()-t.start
      this.playing=true
      if(!this.player.muted)this.send({type:'playback_started',turn_id:t.id})
      this.render()
    },err=>{
      if(this.turn!==t)return
      this.playing=false
      if(err){
        t.error=t.playFailed=true
        t.queue=[]
        this.send({type:'playback_paused',turn_id:t.id})
        notify('Trình duyệt chặn phát hoặc không giải mã được. Hãy nhấn Đọc lại.')
      }
      this.playNext(t)
      this.render()
    })
  }
  replay(blob){
    if(!blob) return notify('Bản ghi đã hết hạn.')
    if(this.recording) this.stopMic()
    this.interrupt()
    this.player.unlock()
    this.player.play(blob,()=>{this.playing=true;this.render()},err=>{
      this.playing=false;this.render()
      if(err)notify('Không phát được bản ghi.')
    },true)
  }
  async history(){
    if(!this.user){$('historyNote').textContent='Đăng nhập hoặc dùng thử để xem lịch sử.';return}
    try{
      this.chats=await this.api('conversations')
      historyList(this.chats,(sid,match)=>this.select(sid,match))
    }catch(e){notify(e.message)}
  }
  async select(sid,match) {
    this.end()
    const gen=this.epoch
    try {
      const chat=sid?await this.api('conversations/'+sid):null
      if(gen!==this.epoch)return
      this.setSid(sid)
      $('textPromptInput').value=''
      this.tab('voicebot')
      $('chatMode').click()
      if(chat)this.transcript.show(chat,match)
      else this.transcript.clear()
    }catch(e){notify(e.message)}
  }
  async remove(all){
    this.end()
    try{
      await this.api('conversations'+(all?'':'/'+this.sid),'DELETE')
      this.setSid(null)
      this.transcript.clear()
      if(all) await this.history()
      notify(all?'Đã xóa toàn bộ lịch sử của bạn.':'Đã xóa cuộc trò chuyện.')
    }catch(e){notify(e.message)}
  }
  async export(json){
    if(!this.sid) return notify('Chưa có tin nhắn để xuất.')
    if(this.turn)return notify('Chờ lượt hiện tại kết thúc trước khi xuất.')
    try{exportChat(await this.api('conversations/'+this.sid),json)}catch(e){notify(e.message)}
  }
  bind(){
    const f=$('authLoginForm')
    this.channel=typeof BroadcastChannel==='function'?new BroadcastChannel('vb.account'):null
    if(this.channel)this.channel.onmessage=()=>{this.resetAccount();this.restore()}
    $('account').onclick=()=>this.requireUser()
    $('closeAuth').onclick=()=>$('loginModal').close()
    $('loginModal').onclose=()=>f.reset()
    $('logout').onclick=()=>this.logout()
    $('quickDemoLoginBtn').onclick=()=>this.authenticate('demo')
    $('switchAuth').onclick=()=>{
      this.register=!this.register
      $('displayLabel').hidden=!this.register
      f.elements.name.required=this.register
      f.elements.password.autocomplete=this.register?'new-password':'current-password'
      $('authTitle').textContent=$('submitLoginBtn').textContent=this.register?'Tạo tài khoản':'Đăng nhập'
      $('switchAuth').textContent=this.register?'Đã có tài khoản':'Tạo tài khoản'
      $('authError').textContent=''
    }
    f.onsubmit=e=>{e.preventDefault();this.authenticate(this.register?'register':'login')}
    $('dismiss').onclick=hideNotice
    $('mainMicBtn').onclick=()=>{
      if(this.getting||this.hold) return
      if(this.recording)this.stopMic()
      else this.startMic()
    }
    $('recordLight').onclick=()=>this.stopMic()
    $('endCall').onclick=()=>this.end()
    $('interrupt').onclick=()=>this.interrupt()
    $('mute').onclick=()=>{
      this.player.muted=!this.player.muted
      if(this.player.audio)this.player.audio.muted=this.player.muted
      if(this.turn&&this.playing)this.send({type:this.player.muted?'playback_paused':'playback_started',turn_id:this.turn.id})
      this.render()
    }
    const input=$('textPromptInput')
    $('composer').onsubmit=e=>{
      e.preventDefault()
      if(input.value.trim()&&!this.composing)this.request('user_text',{text:input.value.trim()})
    }
    input.oncompositionstart=()=>this.composing=true
    input.oncompositionend=()=>this.composing=false
    input.onkeydown=e=>{if(e.key==='Enter'&&(e.isComposing||e.keyCode===229))e.preventDefault()}
    $('welcome').querySelectorAll('button').forEach(b=>b.onclick=()=>{input.value=b.textContent;input.focus()})
    window.addEventListener('keydown',e=>{
      if(document.querySelector('dialog[open]'))return
      if(e.key==='Escape'){
        if(document.body.classList.contains('drawer')) $('closeDrawer').click()
        else if(!$('actions').hidden){$('tools').click();$('tools').focus()}
        else this.interrupt()
      }
      if(e.code!=='Space'||e.isComposing||e.repeat||e.altKey||e.ctrlKey||e.metaKey||
        $('voicebot').hidden||this.hold||this.getting||e.target.closest('button,a,input,select,textarea,summary,[contenteditable]'))return
      e.preventDefault()
      if(this.recording)this.hold='continuous'
      else this.startMic(true)
    })
    window.addEventListener('keyup',e=>{if(e.code==='Space')this.release()})
    window.addEventListener('blur',()=>this.release())
    document.addEventListener('visibilitychange',()=>{if(document.hidden)this.release()})
    window.addEventListener('pagehide',()=>this.end())
    window.addEventListener('pageshow',e=>{if(e.persisted){this.resetAccount();this.restore()}})
    $('newChat').onclick=$('another').onclick=()=>this.requireUser()&&this.select(null)
    $('reload').onclick=()=>this.sid?this.select(this.sid):notify('Chưa có cuộc trò chuyện.')
    $('historyRefreshBtn').onclick=()=>this.history()
    $('historySearchInput').oninput=()=>historyList(this.chats||[],(sid,match)=>this.select(sid,match))
    $('deleteOne').onclick=()=>this.sid?ask('Xóa phiên này?','Toàn bộ tin nhắn trong cuộc trò chuyện đang mở sẽ bị xóa.',()=>this.remove(false)):notify('Chưa có phiên để xóa.')
    $('historyClearAllBtn').onclick=()=>this.requireUser()&&ask('Xóa mọi cuộc trò chuyện?','Thao tác này xóa vĩnh viễn lịch sử của tài khoản đang dùng.',()=>this.remove(true))
    $('exportTxtBtn').onclick=()=>this.export(false)
    $('exportJsonBtn').onclick=()=>this.export(true)
    $('preview').onclick=()=>{
      const {voice,rate}=this.prefs.value()
      this.request('preview',{voice,rate})
    }
    $('defaults').onclick=()=>{
      if(!this.prefs.defaults)return
      this.prefs.fill(this.prefs.defaults)
      this.prefs.mark(true)
    }
    $('preferences').onsubmit=async e=>{
      e.preventDefault()
      if(!this.requireUser())return
      const settings=this.prefs.value()
      try{
        await this.connect()
        this.saveDevice=settings.device
        this.saveId=key()
        if(!this.send({type:'update_settings',request_id:this.saveId,...pick(settings)}))throw Error()
      }catch{notify('Chưa áp dụng được. Hãy thử lại.')}
    }
  }
}
new VoicebotClient()
