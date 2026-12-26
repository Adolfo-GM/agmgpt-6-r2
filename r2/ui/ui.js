'use strict';
const $=id=>document.getElementById(id);
const node=(tag,cls,text)=>{
  const el=document.createElement(tag);
  if(cls)el.className=cls;
  if(text!==undefined)el.textContent=text;
  return el;
};
const svg=name=>{
  const ns='http://www.w3.org/2000/svg',el=document.createElementNS(ns,'svg'),use=document.createElementNS(ns,'use');
  use.setAttribute('href','#'+name); el.setAttribute('aria-hidden','true'); el.append(use);return el;
};
const iconButton=(icon,label,handler)=>{
  const el=node('button','icon-button');
  el.title=label;el.setAttribute('aria-label',label);el.append(svg(icon));
  el.onclick=handler;return el;
};
const copyBtn=(text,label='Copy reply')=>{
  const btn=iconButton('copy',label,async()=>{
    try{
      await navigator.clipboard.writeText(text);
      btn.replaceChildren(svg('tick'));$('srstatus').textContent='Copied';
      setTimeout(()=>btn.replaceChildren(svg('copy')),1500);
    }catch{notice('Select the text and press Ctrl+C to copy it.');}
  });return btn;
};
// Render generated content exclusively as text nodes. Support inline code,
// bold text and fenced code while keeping generated HTML and URLs inert.
function markdown(dest,text){
  dest.replaceChildren();
  let cursor=0;
  const inline=s=>{
    let offset=0;
    for(const match of s.matchAll(/(\x60[^\x60\n]+\x60|\*\*[^*\n]+\*\*)/g)){
      const bold=match[0][0]==='*',n=bold?2:1;
      dest.append(s.slice(offset,match.index),node(bold?'strong':'code','',match[0].slice(n,-n)));
      offset=match.index+match[0].length;
    }
    dest.append(s.slice(offset));
  };
  for(const m of text.matchAll(/\x60{3}([A-Za-z0-9+#.-]*)[ \t]*\r?\n([\s\S]*?)(?:\x60{3}|$)/g)){
    inline(text.slice(cursor,m.index));
    const box=node('pre'),bar=node('div','codebar',m[1]||'Code');
    const code=m[2].replace(/\n$/,'');
    bar.append(copyBtn(code,'Copy code'));box.append(bar,node('code','',code));dest.append(box);
    cursor=m.index+m[0].length;
  }
  inline(text.slice(cursor));
}
function notice(text=''){
  $('notice').hidden=!text;$('notice').textContent=text;
}
const input=$('prompt'),thread=$('thread'),messages=$('messages');
let mode='balanced',connection={},running=null,follow=true,workId=0;
let historyList=[],chat={turns:[],draft:''};
function setTheme(value){
  document.documentElement.dataset.theme=value;
  $('theme').replaceChildren(svg(value==='dark'?'sun':'moon'));
  $('theme').title=value==='dark'?'Use light theme':'Use dark theme';
  $('theme').setAttribute('aria-label',$('theme').title);
  document.querySelector('meta[name=theme-color]').content=value==='dark'?'#141416':'#f9f8f5';
}
let preferred='dark';
try{preferred=localStorage.getItem('agm-theme')||preferred;}catch{}
setTheme(preferred==='light'?'light':'dark');
$('theme').onclick=()=>{
  const next=document.documentElement.dataset.theme==='dark'?'light':'dark';
  setTheme(next);try{localStorage.setItem('agm-theme',next);}catch{}
};
function describe(){
  const items=[['Parameters','33,555,968'],['Context window','1,024 tokens'],['Layers','8 unique · 12 effective']];
  if(connection.pretrain_tokens)items.push(['Pretraining',Math.round(connection.pretrain_tokens/1e6).toLocaleString()+'M tokens']);
  if(connection.fine_tune_tokens)items.push(['Fine-tuning',(connection.fine_tune_tokens/1e6).toFixed(1)+'M tokens']);
  if(connection.preview)items.push(['Checkpoint','Training preview']);
  items.push(['Compute',({cuda:'NVIDIA GPU',cpu:'CPU',auto:'Automatic'})[connection.device]||'Local']);
  const dl=$('specs');dl.replaceChildren();
  for(const [key,value] of items)dl.append(node('dt','',key),node('dd','',value));
}
async function status(){
  try{
    const response=await fetch('/api/status',{cache:'no-store'});
    if(!response.ok)throw new Error();
    connection=await response.json();
    if(!connection.available)notice('AGM is waiting for a saved model.');
  }catch{connection={available:false};notice('AGM is offline. Start the local server and try again.');}
  describe();
}
$('model').onclick=()=>{$('about').showModal();status();};
$('tune').onclick=()=>$('settings').showModal();
document.querySelectorAll('.close').forEach(b=>b.onclick=()=>b.closest('dialog').close());
document.querySelectorAll('dialog').forEach(el=>{
  el.onclick=e=>{
    if(e.target!==el)return;
    const r=el.getBoundingClientRect();
    if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)el.close();
  };
});
document.querySelectorAll('[data-style]').forEach(b=>b.onclick=()=>{
  mode=b.dataset.style;
  document.querySelectorAll('[data-style]').forEach(el=>el.setAttribute('aria-pressed',String(el===b)));
  $('tune').querySelector('span').textContent=mode[0].toUpperCase()+mode.slice(1);
  $('settings').close();input.focus();
});
function controls(){
  $('send').disabled=!running&&!input.value.trim();
  const verb=running?'Stop generation':'Send message';
  $('send').title=verb;$('send').setAttribute('aria-label',verb);
  $('send').replaceChildren(svg(running?'stop':'arrow'));
  $('keys').textContent=running?'Esc to stop':input.value.length>650?input.value.length+' characters':'Enter to send';
  if(!running)$('keys').title='Shift + Enter for a new line';
  $('tune').disabled=!!running;
}
function resize(){
  input.style.height='auto';input.style.height=Math.max(34,input.scrollHeight)+'px';
  chat.draft=input.value;controls();
}
function scrollDown(){
  if(follow){thread.scrollTop=thread.scrollHeight;$('jump').hidden=true;}
}
thread.addEventListener('scroll',()=>{
  follow=thread.scrollHeight-thread.scrollTop-thread.clientHeight<64;
  $('jump').hidden=follow||thread.hidden;
},{passive:true});
$('jump').onclick=()=>{follow=true;scrollDown();};
window.addEventListener('resize',()=>{resize();scrollDown();});
input.addEventListener('input',()=>{resize();if(!running)notice();});
input.onkeydown=e=>{
  if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){
    e.preventDefault();if(!running)send(input.value);
  }
};
document.addEventListener('keydown',e=>{
  if(document.querySelector('dialog[open]'))return;
  if(e.key==='Escape'&&running)running.abort();
  if(e.key.toLowerCase()==='o'&&(e.ctrlKey||e.metaKey)&&e.shiftKey){
    e.preventDefault();newChat();
  }
});
function emptyMode(empty){
  $('app').classList.toggle('empty',empty);
  thread.hidden=empty;$('welcome').hidden=!empty;$('starters').hidden=!empty;
  $('jump').hidden=true;
}
function drawTurn(turn,idx,waiting=false){
  const mine=node('div','turn user',turn.user);mine.setAttribute('aria-label','You');
  const bot=node('div','turn bot');bot.setAttribute('aria-label','AGM');
  const avatar=node('img','avatar');avatar.alt='';avatar.src='/badge.svg';
  const entry=node('div','entry'),body=node('div','body'),meta=node('div','meta');
  entry.append(body,meta);bot.append(avatar,entry);messages.append(mine,bot);
  if(waiting){
    const dots=node('span','dots');dots.append(node('i'),node('i'),node('i'));body.append(dots);
  }else finishTurn(turn,idx,body,meta);
  return {body,meta};
}
function finishTurn(turn,idx,body,meta){
  meta.replaceChildren();
  if(turn.reply){
    markdown(body,turn.reply);meta.append(copyBtn(turn.reply));
  }else{
    body.textContent=turn.error||'Reply stopped.';
    if(turn.error)body.classList.add('error');
  }
  if(idx===chat.turns.length-1){
    const button=iconButton('redo','Try again',()=>{
      if(running)return;
      chat.turns.pop();render();send(turn.user,true);
    });
    button.classList.add('retry');meta.append(button);
  }
  const notes=[];
  if(turn.error&&turn.reply)notes.push(turn.error);
  if(turn.reason==='length')notes.push('Reply limit reached');
  if(turn.reason==='stopped')notes.push('Stopped');
  if(turn.cropped)notes.push('Using recent messages');
  if(notes.length)meta.append(node('span','note',notes.join(' · ')));
}
function render(){
  messages.replaceChildren();emptyMode(!chat.turns.length);
  chat.turns.forEach((turn,i)=>drawTurn(turn,i));
  document.title=chat.turns.length?'Chat · AGM':'AGM · AgmGPT-6-r2';
  input.value=chat.draft||'';resize();notice();follow=true;scrollDown();input.focus();
}
function interrupt(){
  if(running){
    running.abort();running=null;workId++;
    const last=chat.turns.at(-1);if(last)last.reason='stopped';
  }
}
function newChat(){
  interrupt();chat={turns:[],draft:''};render();
}
$('fresh').onclick=newChat;
$('sessions').onclick=()=>{
  const list=$('list');list.replaceChildren();
  if(!historyList.length)list.append(node('p','', 'No chats in this tab yet.'));
  for(const item of historyList){
    const b=node('button');b.append(svg('bubble'),node('span','',item.turns[0].user));
    b.setAttribute('aria-current',String(item===chat));
    b.onclick=()=>{
      $('history-panel').close();
      if(chat===item)return;interrupt();chat=item;render();
    };list.append(b);
  }
  $('download').disabled=$('forget').disabled=!chat.turns.length;
  $('history-panel').showModal();
};
$('download').onclick=()=>{
  const text=chat.turns.map(t=>'You\n'+t.user+'\n\nAGM\n'+(t.reply||t.error||'')).join('\n\n');
  const url=URL.createObjectURL(new Blob(['AGM · AgmGPT-6-r2\n\n'+text+'\n'],{type:'text/plain;charset=utf-8'}));
  const link=node('a');link.download='AGM-chat-'+new Date().toISOString().slice(0,10)+'.txt';link.href=url;link.click();
  setTimeout(()=>URL.revokeObjectURL(url),1500);
};
$('forget').onclick=()=>{
  if(!confirm('Delete this chat from the tab?'))return;
  historyList=historyList.filter(item=>item!==chat);
  $('history-panel').close();newChat();
};
async function send(raw,retry=false){
  if(running||!raw.trim())return;
  notice();
  const user=raw.trim();
  const history=chat.turns.filter(t=>t.reply&&!t.error).slice(-32).map(t=>({user:t.user,reply:t.reply}));
  const turn={user,reply:''};
  const id=++workId;
  running=new AbortController();
  const signal=running.signal;
  if(!retry||input.value.trim()===user)input.value='';
  resize();emptyMode(false);
  historyList=[chat,...historyList.filter(item=>item!==chat)];
  chat.turns.push(turn);
  document.title='Chat · AGM';
  messages.querySelector('.retry')?.remove();
  const idx=chat.turns.length-1;
  const {body,meta}=drawTurn(turn,idx,true);follow=true;scrollDown();controls();
  const update=e=>{
    if(id!==workId||signal.aborted)return;
    if(e.type==='loading'){body.textContent='Loading AGM…';}
    if(e.type==='start'){
      connection.device=e.device;describe();
      turn.cropped=history.length>e.history_used;
    }
    if(e.type==='token'||e.type==='done'){
      turn.reply=e.text; body.textContent=turn.reply;scrollDown();
      if(e.type==='done')turn.reason=e.reason;
    }
    if(e.type==='error')throw new Error(e.error);
  };
  try{
    const response=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({message:user,history,style:mode,limit:Number($('limit').value)}),signal});
    if(!response.ok)throw new Error((await response.json()).error||'Could not send your message.');
    const reader=response.body.getReader(),decoder=new TextDecoder();
    let buffer='';
    while(true){
      const {value,done}=await reader.read();
      buffer+=decoder.decode(value,{stream:!done});
      const lines=buffer.split('\n');buffer=lines.pop();
      for(const line of lines)if(line.trim())update(JSON.parse(line));
      if(done){if(buffer.trim())update(JSON.parse(buffer));break;}
    }
    if(!turn.reason&&!signal.aborted)throw new Error('Connection closed before AGM finished.');
    if(!turn.reply.trim()&&!signal.aborted)throw new Error('No reply was generated. Try again.');
  }catch(e){
    if(signal.aborted)turn.reason='stopped';
    else turn.error=e instanceof TypeError?'Cannot reach AGM. Start the local server and try again.':e.message;
  }finally{
    if(id===workId){
      if(signal.aborted)turn.reason='stopped';
      if(turn.error&&!turn.reply&&!input.value)input.value=user;
      running=null;finishTurn(turn,idx,body,meta);resize();scrollDown();
      $('srstatus').textContent=turn.reply||turn.error||'Stopped.';
      if(!document.querySelector('dialog[open]')&&window.innerWidth>640)input.focus();
    }
  }
}
$('compose').onsubmit=e=>{e.preventDefault();if(running)running.abort();else send(input.value);};
document.querySelectorAll('[data-say]').forEach(el=>el.onclick=()=>send(el.dataset.say));
const ideas=['Ask me a fun question','Tell me a random fact','Give me a riddle','Tell me a very short story','Give me a silly idea','Tell me a pun','Give me a writing prompt','Ask me something weird'];
let last=-1;
$('surprise').onclick=()=>{
  let n;do{n=Math.floor(Math.random()*ideas.length);}while(n===last);
  last=n;send(ideas[n]);
};
status();resize();
