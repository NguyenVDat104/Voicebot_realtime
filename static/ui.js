export const $ = id => document.getElementById(id)
export function node(tag, text, cls) {
  const el = document.createElement(tag)
  if (text != null) el.textContent = text
  if (cls) el.className = cls
  return el
}
const paths = {
  wave:'M2 9v6m5-10v14m5-17v20m5-16v12m5-9v6',
  history:'M3 11a9 9 0 1 1 2 7M3 5v6h6m3-4v6l3 2',
  chart:'M4 20V10m7 10V4m7 16v-7M2 20h20',
  settings:'M4 6h8m4 0h4M4 12h2m4 0h10M4 18h10m4 0h2M12 6a2 2 0 1 1 4 0 2 2 0 1 1-4 0M6 12a2 2 0 1 1 4 0 2 2 0 1 1-4 0M14 18a2 2 0 1 1 4 0 2 2 0 1 1-4 0',
  book:'M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5q-5-2-10 1v14',
  plus:'M12 5v14M5 12h14', x:'M6 6l12 12M18 6 6 18',
  user:'M8 8a4 4 0 1 1 8 0 4 4 0 1 1-8 0M4 21a8 6 0 0 1 16 0',
  logout:'M10 4H4v16h6m-1-8h12m-5-5 5 5-5 5',
  menu:'M3 5h18v14H3zM9 5v14', chat:'M3 6q0-2 2-2h14q2 0 2 2v10q0 2-2 2H9l-6 4ZM8 9h8m-8 4h5',
  expand:'M4 9V4h5m6 0h5v5m0 6v5h-5M4 15v5h5',
  mic:'M9 6a3 3 0 0 1 6 0v6a3 3 0 0 1-6 0ZM5 11a7 7 0 0 0 14 0m-7 7v4m-3 0h6',
  micOff:'M3 3l18 18M9 5a3 3 0 0 1 6 1v5M9 9v3a3 3 0 0 0 5 2m-9-3a7 7 0 0 0 11 6m3-6v2m-7 5v4',
  audio:'M3 9h4l5-4v14l-5-4H3ZM16 9q3 3 0 6m3-9q6 6 0 12',
  silent:'M3 9h4l5-4v14l-5-4H3ZM17 10l5 5m0-5-5 5',
  stop:'M6 6h12v12H6Z', end:'M2 14c0-7 20-7 20 0v2h-5l-1-3q-4-2-8 0l-1 3H2Z',
  more:'M5 12h.1m6.9 0h.1m6.9 0h.1', reload:'M4 10a8 8 0 1 1 2 8M4 4v6h6',
  trash:'M4 6h16M6 6l1 15h10l1-15M9 6V3h6v3m-5 4v7m4-7v7',
  download:'M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5', down:'M12 4v16M5 13l7 7 7-7',
  send:'M12 20V4m-7 7 7-7 7 7', play:'M7 4l13 8-13 8Z',
  spark:'M10 3Q10 12 2 13q8 0 8 9 1-9 9-9-8-1-9-10M19 2v6m-3-3h6',
  copy:'M8 8h12v13H8zM4 16V4h11'
}
export function icon(button, name, label) {
  const ns='http://www.w3.org/2000/svg'
  if (label) button.setAttribute('aria-label',label)
  button.title = label || button.getAttribute('aria-label') || button.textContent.trim()
  if (button.querySelector('svg') && button.dataset.icon===name) return
  button.querySelector('svg')?.remove()
  const svg=document.createElementNS(ns,'svg'), path=document.createElementNS(ns,'path')
  for (const [k,v] of Object.entries({viewBox:'0 0 24 24',fill:name==='stop'?'currentColor':'none',
    stroke:'currentColor','stroke-linecap':'round','stroke-linejoin':'round',
    'stroke-width':name==='more'?4:1.8,'aria-hidden':true})) svg.setAttribute(k,v)
  path.setAttribute('d',paths[name])
  svg.append(path)
  button.prepend(svg)
  button.dataset.icon=name
}
export function action(name, label, handler, text='') {
  const btn=node('button',text)
  btn.type='button'
  icon(btn,name,label)
  btn.onclick=handler
  return btn
}
export function download(name, content, type='application/json') {
  const a=node('a')
  a.href=URL.createObjectURL(new Blob([content],{type:type+';charset=utf-8'}))
  a.download=name
  a.click()
  setTimeout(()=>URL.revokeObjectURL(a.href),500)
}
export function ask(title, detail, yes) {
  const box=$('confirmBox')
  $('confirmTitle').textContent=title
  $('confirmText').textContent=detail
  box.returnValue=''
  box.showModal()
  box.onclose=()=>{if(box.returnValue==='yes') yes()}
}
export function notify(text, label, retry) {
  clearTimeout(notify.timer)
  $('noticeText').textContent=text
  $('retry').hidden=!retry
  $('retry').textContent=label||''
  $('retry').onclick=()=>{hideNotice();retry?.()}
  $('notice').hidden=false
  if(!retry) notify.timer=setTimeout(hideNotice,5000)
}
export function hideNotice() {
  clearTimeout(notify.timer)
  $('notice').hidden=true
  $('retry').onclick=null
}
export function storage(key, value, tab=false) {
  try {
    const db=tab?sessionStorage:localStorage
    if(value===undefined) return JSON.parse(db.getItem(key)||'null')
    if(value===null) db.removeItem(key)
    else db.setItem(key,JSON.stringify(value))
    return true
  } catch {
    notify('Không đọc hoặc lưu được cài đặt trên trình duyệt.')
    return false
  }
}
export const date = ms => new Date(ms).toLocaleString('vi-VN')
export function wireLayout(onTab) {
  document.querySelectorAll('[data-icon]').forEach(b=>icon(b,b.dataset.icon))
  const small=matchMedia('(max-width:960px)'), body=document.body
  function drawer(open=false) {
    body.classList.toggle('drawer',open)
    $('main').inert=open
    $('sidebarToggleBtn').setAttribute('aria-expanded',small.matches?open:!body.classList.contains('folded'))
    if(open) $('closeDrawer').focus()
  }
  $('sidebarToggleBtn').onclick=()=>{
    if(!small.matches) body.classList.toggle('folded')
    drawer(small.matches)
  }
  $('shade').onclick=$('closeDrawer').onclick=()=>{drawer();$('sidebarToggleBtn').focus()}
  small.onchange=()=>drawer()
  drawer()
  function mode(voiceOnly) {
    $('voicebot').classList.toggle('voiceOnly',voiceOnly)
    $('voiceMode').setAttribute('aria-pressed',voiceOnly)
    $('chatMode').setAttribute('aria-pressed',!voiceOnly)
  }
  $('voiceMode').onclick=()=>mode(true)
  $('chatMode').onclick=()=>mode(false)
  if(!document.fullscreenEnabled) $('fullscreen').hidden=true
  $('fullscreen').onclick=async()=>{
    try { if(document.fullscreenElement) await document.exitFullscreen()
      else await document.documentElement.requestFullscreen()
    }catch{notify('Trình duyệt không cho phép toàn màn hình.')}
  }
  const menu=open=>{
    $('actions').hidden=!open
    $('tools').setAttribute('aria-expanded',open)
  }
  $('tools').onclick=()=>menu($('actions').hidden)
  document.addEventListener('click',e=>{if(!e.target.closest('#tools')) menu(false)})
  const tab=id=>{
    const btn=document.querySelector('[data-tab="'+id+'"]')
    document.querySelectorAll('[data-tab]').forEach(b=>b.removeAttribute('aria-current'))
    btn.setAttribute('aria-current','page')
    $('pageTitle').textContent=btn.textContent
    $('modes').hidden=id!=='voicebot'
    document.querySelectorAll('.tab-pane').forEach(p=>p.hidden=p.id!==id)
    drawer()
    if(small.matches) $('sidebarToggleBtn').focus()
    onTab(id)
  }
  document.querySelectorAll('[data-tab]').forEach(b=>b.onclick=()=>tab(b.dataset.tab))
  const size=()=>{if(window.visualViewport) document.documentElement.style.setProperty('--vh',visualViewport.height+'px')}
  window.visualViewport?.addEventListener('resize',size)
  size()
  return tab
}
