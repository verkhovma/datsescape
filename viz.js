"use strict";
const $ = id => document.getElementById(id);
const canvas=$("view"), mini=$("mini");
const mint="#51edcc", coral="#ff7183", yellow="#ffce56", purple="#c598ff", green="#8cff94";
const labels={move:"Движение",dash:"Рывок",turn:"Поворот",heal:"Лечение",wait:"Ожидание",recall:"Отзыв",
  wall:"Стена",border:"Граница",collision:"Столкновение",spawn:"Чужой старт",trap:"Ловушка",teleport:"Телепорт",
  invalid:"Ошибка команды",dead:"Гибель",recalled:"Отозвана",noCheese:"Нет сыра",hatch:"Люк",
  coins:"Монета",cheese:"Сыр",boots:"Сапоги",cap:"Кепка",armor:"Броня",belt:"Пояс",bag:"Мешок",
  watch:"Наблюдение",waiting:"Ожидание",accepted:"Ход принят",rejected:"Ход отклонён",unknown:"Нет подтверждения","dry-run":"Пробный расчёт"};
const layers={walls:"Стены",floor:"Проходы",vision:"Поле зрения",walked:"Уже проходили",paths:"Маршруты",trail:"Следы отряда",
  loot:"Добыча",danger:"Ловушки и шары",enemy:"Противники",base:"Стартовые зоны",exit:"Эвакуация",grid:"Сетка"};
const show={};
for(const [id,name] of Object.entries(layers)){
  const input=document.createElement("input"),label=document.createElement("label");
  input.type="checkbox";show[id]=input.checked=true;input.onchange=()=>{show[id]=input.checked;draw()};
  label.append(input,name);$("checks").append(label);
}
$("layers").onclick=()=>{$("checks").hidden=!$("checks").hidden};
let state, historyList=[], frames=[], idx=0, selected=null, follow=false, mode="squad", realtime=true;
let sequence=0, timer=null, pointer=null, miniCam, seen=new Map(), walks={}, loadedKey="";
const numbers=new Map();
const cam={x:0,y:0,z:9};
let requested=new URLSearchParams(location.search);
const clamp=(n,a,b)=>Math.min(b,Math.max(a,n));
const key=p=>p.join(",");
const nfmt=n=>n.toLocaleString("ru-RU");
const zone=()=>state.exits?.[0]||state.center.hint||state.center.estimate;
const mouseId=(m,i)=>m.id||String(i);
const numberOf=(m,i)=>numbers.get(mouseId(m,i))??(i+1);
const active=()=>state.mice.findIndex((m,i)=>mouseId(m,i)===selected);
const world=()=>state.size?[0,0,state.size[0]-1,state.size[1]-1]:state.bounds||[0,0,20,20];
function box(points){
  if(!points.length)return state.bounds||world();
  const xs=points.map(p=>p[0]),ys=points.map(p=>p[1]);
  return [Math.min(...xs),Math.min(...ys),Math.max(...xs),Math.max(...ys)];
}
function camera(rect,w,h,pad,limit){
  const [x,y,r,b]=rect;
  return {x:(x+r)/2,y:(y+b)/2,z:clamp(Math.min(w/(r-x+pad),h/(b-y+pad)),.08,limit)};
}
function fit(what){
  mode=what;follow=false;reframe();draw();
}
function reframe(){
  if(!state)return;
  const w=canvas.clientWidth,h=canvas.clientHeight;
  if(follow&&active()>=0){
    [cam.x,cam.y]=state.mice[active()].pos;
  }else if(mode){
    let rect=mode==="world"?world():state.bounds||world();
    if(mode==="squad")rect=box(state.mice.map(m=>m.pos));
    if(mode==="exit"&&zone())rect=box(state.exits?.length?state.exits:[zone()]);
    Object.assign(cam,camera(rect,Math.max(120,w-100),Math.max(120,h-160),
        mode==="squad"?16:mode==="exit"?22:6,26));
  }
}
function surface(el,camera){
  const w=el.clientWidth,h=el.clientHeight,ratio=window.devicePixelRatio||1;
  if(el.width!==Math.round(w*ratio)||el.height!==Math.round(h*ratio)){
    el.width=Math.round(w*ratio);el.height=Math.round(h*ratio);
  }
  const g=el.getContext("2d");
  g.setTransform(ratio,0,0,ratio,0,0);g.fillStyle="#0a111c";g.fillRect(0,0,w,h);
  const z=camera.z, X=x=>(x-camera.x)*z+w/2,Y=y=>(y-camera.y)*z+h/2;
  function cells(points,color,width=1,raise=false){
    g.fillStyle=color;
    for(const [x,y] of points||[]){
      const u=X(x),v=Y(y);
      if(u< -z||v< -z||u>w+z||v>h+z)continue;
      const d=Math.max(1,z*width),l=Math.round(u-d/2),t=Math.round(v-d/2);
      const a=Math.max(1,Math.round(u+d/2)-l),b=Math.max(1,Math.round(v+d/2)-t);
      g.fillRect(l,t,a,b);
      if(raise&&z>6){g.fillStyle="#91a4c5";g.fillRect(l,t,a,Math.max(1,z*.1));g.fillStyle=color}
    }
  }
  function circle(p,r,color,stroke,lw=1.5){
    g.beginPath();g.arc(X(p[0]),Y(p[1]),r,0,Math.PI*2);
    if(color){g.fillStyle=color;g.fill()}
    if(stroke){g.strokeStyle=stroke;g.lineWidth=lw;g.stroke()}
  }
  function line(path,color,lw=1,dash=[]){
    if(!path?.length)return;
    g.beginPath();g.strokeStyle=color;g.lineWidth=lw;g.setLineDash(dash);
    path.forEach(([x,y],i)=>i?g.lineTo(X(x),Y(y)):g.moveTo(X(x),Y(y)));g.stroke();g.setLineDash([]);
  }
  function label(text,x,y,color,size=12){
    g.fillStyle=color;g.textAlign="center";g.textBaseline="middle";
    g.font="600 "+size+"px Consolas, monospace";g.fillText(text,x,y);
  }
  return {w,h,g,z,X,Y,cells,circle,line,label};
}
function draw(){
  if(!state)return;
  document.querySelectorAll("[data-fit]").forEach(b=>b.classList.toggle("on",b.dataset.fit===mode));
  $("follow").classList.toggle("on",follow);
  const {w,h,g,z,X,Y,cells,circle,line,label}=surface(canvas,cam),s=state;
  if(show.grid){
    const step=z<1?100:z<4?25:z<12?10:5;
    for(let i=Math.floor((cam.x-w/2/z)/step)*step;X(i)<w;i+=step){
      g.fillStyle="#172334";g.fillRect(Math.round(X(i-.5)),0,1,h);label(i,X(i),h-50,"#607991",11);
    }
    for(let i=Math.floor((cam.y-h/2/z)/step)*step;Y(i)<h;i+=step){
      g.fillStyle="#172334";g.fillRect(0,Math.round(Y(i-.5)),w,1);label(i,w-22,Y(i),"#607991",11);
    }
  }
  if(s.size){
    g.strokeStyle="#475a72";g.lineWidth=1;g.strokeRect(X(-.5),Y(-.5),s.size[0]*z,s.size[1]*z);
    circle([s.size[0]/2,s.size[1]/2],Math.min(...s.size)*z/2,null,"#293d54",1);
  }
  const tile=z>8&&show.grid?1-1/z:1;
  if(show.floor)cells(s.passable,"#22344a",tile);
  if(show.vision)cells(s.visible_cells,"#285369",tile);
  if(show.walked)cells(s.walked,"#206052",tile);
  if(show.walls){cells(s.walls,"#566a89",tile,true);if(show.vision)cells(s.visible_walls,"#7b93ae",tile,true)}
  if(show.base)cells(s.spawn_cells,"#775fac",tile);
  if(show.danger){
    cells(s.suspect,"#b64157",tile);
    for(const pos of s.predicted_balls||[])circle(pos,clamp(z*.42,5,15),null,"#ffb36f",2);
    cells(s.ball_cells,"#c2653a80",tile);cells(s.danger,"#f149568f",tile);
    for(const t of s.traps){
      const a=clamp(z*.36,3,13);
      g.save();g.translate(X(t.pos[0]),Y(t.pos[1]));g.rotate(Math.PI/4);
      g.fillStyle=t.active_now?"#ff9255":"#986951";g.fillRect(-a,-a,a*2,a*2);g.restore();
      if(z>14)label(t.active_now?"!":t.reactivate_turn-s.turn_no,X(t.pos[0]),Y(t.pos[1]),"#180e09");
    }
    for(const b of s.balls)circle(b.pos,clamp(z*.42,5,15),"#080f1a","#ff9966",2);
  }
  if(show.exit&&zone()){
    if(s.exits?.length||s.center.hint){
      cells(s.exits?.length?s.exits:[zone()],"#3aa762",tile);
      for(const p of s.exits?.length?s.exits:[zone()])circle(p,Math.max(4,z*.34),null,green,2);
    }else{
      const [x,y]=zone();
      g.setLineDash([4,4]);circle(zone(),15,null,green);g.setLineDash([]);
      label("+",X(x),Y(y),green,17);label("ЦЕНТР ≈",X(x),Y(y)+28,green,11);
    }
  }
  if(show.loot)for(const r of s.resources){
    const [x,y]=r.pos,coin=r.kind==="coins",a=clamp(z*.32,3,13);
    g.globalAlpha=s.turn_no-r.last_seen_turn>10?.58:1;
    circle(r.pos,a,coin?yellow:purple,"#1a1b2e",1.2);
    if(z>17)label(coin?"₵":r.kind==="cheese"?"С":"?",X(x),Y(y),"#342237",Math.min(15,z*.5));
    g.globalAlpha=1;
  }
  if(show.trail)for(const [id,pts] of Object.entries(walks))line(pts,id===selected?"#65bdff":"#5098ca99",2,[4,4]);
  if(show.paths)for(const a of s.actions){
    const m=s.mice[a.mouse_index];if(!m||!a.path?.length)continue;
    const color=a.kind==="dash"?"#ffb460":mint;
    const path=[m.pos,...a.path];line(path,"#092532",5);line(path,color,2.2);
    circle(path.at(-1),clamp(z*.2,2.5,6),color,"#092532",1.3);
  }
  function unit(m,i,enemy){
    const x=X(m.pos[0]),y=Y(m.pos[1]),sel=!enemy&&i===active(),col=enemy?coral:mint;
    const r=clamp(z*.45,enemy?4:7,enemy?12:16);
    if(show.trail&&enemy)line(m.walked,"#ff768788",2,[3,3]);
    if(sel)circle(m.pos,r+6,"#52efce26","#edfffa",1.6);
    g.save();g.translate(x,y);g.rotate(Math.atan2(m.facing[1],m.facing[0]));
    g.beginPath();g.moveTo(r+7,0);g.lineTo(r-1,-4);g.lineTo(r-1,4);g.closePath();g.fillStyle=col;g.fill();g.restore();
    circle(m.pos,r,col,"#09121e",1.7);
    if(!enemy)label(String(numberOf(m,i)),x,y+.5,"#082a29",clamp(r*1.4,10,15));
    if(enemy&&z>=13)label("×",x,y,"#36111c",14);
    if(z>=8||sel){
      const b=Math.max(16,2*r);
      g.fillStyle="#0b111d";g.fillRect(x-b/2-1,y-r-8,b+2,5);
      g.fillStyle=m.hp<=30?coral:col;g.fillRect(x-b/2,y-r-7,b*m.hp/m.max_hp,3);
      if(m.coins)circle([m.pos[0]+r*.78/z,m.pos[1]+r*.67/z],4,yellow,"#141a21");
    }
  }
  if(show.enemy)s.enemies.forEach((e,i)=>unit(e,i,true));
  s.mice.forEach((m,i)=>{if(i!==active())unit(m,i,false)});
  if(active()>=0)unit(s.mice[active()],active(),false);
  miniCam=camera(world(),mini.clientWidth,mini.clientHeight,5,8);
  const a=surface(mini,miniCam);
  if(s.size)a.circle([s.size[0]/2,s.size[1]/2],Math.min(...s.size)*a.z/2,"#172536","#34485f",1);
  a.cells(s.passable,"#607795");a.cells(s.walls,"#8098b4");
  if(zone())a.circle(zone(),2,green);
  for(const m of s.mice)a.circle(m.pos,2,mint);
  a.g.strokeStyle=mint;a.g.lineWidth=1.4;
  a.g.strokeRect(a.X(cam.x-w/2/z),a.Y(cam.y-h/2/z),w/z*a.z,h/z*a.z);
  $("dimensions").textContent=s.size?s.size.join(" × "):"Изучено";
  $("coords").textContent=Math.round(cam.x)+", "+Math.round(cam.y)+"  ·  "+z.toFixed(1)+" px";
}
const esc=v=>String(v??"—").replace(/[&<>"']/g,c=>"&#"+c.charCodeAt(0)+";");
const title=(m,i)=>"Мышь "+numberOf(m,i);
function action(i){
  if(state.status==="watch"){
    const result=state.moves.find(m=>m.mouseId===state.mice[i].id);
    return result?(labels[result.action]||"Действие")+(result.requested?" "+result.steps+"/"+result.requested:""):"Нет данных";
  }
  return state.recall?"Отзыв":labels[state.actions.find(a=>a.mouse_index===i)?.kind]||"Ожидание";
}
function selectMouse(i){
  selected=mouseId(state.mice[i],i);mode=null;follow=true;
  cam.z=clamp(cam.z,17,32);reframe();sidebar();draw();
}
function sidebar(){
  const s=state;
  $("turn").textContent=s.turn_no;$("left").textContent=s.turns_left??"—";
  $("planLabel").textContent=s.status==="watch"?"Шаги за ход":"План";
  $("ms").textContent=s.status==="watch"?(s.moves.length?s.moves.reduce((n,m)=>n+(m.steps||0),0):"—"):
    s.plan_ms==null?"—":s.plan_ms+" мс";
  $("gold").textContent=s.mice.reduce((a,m)=>a+m.coins,0);
  $("tiles").textContent=nfmt(s.passable.length+s.walls.length);
  $("count").textContent=s.mice.length;$("foes").textContent=s.enemies.length;
  $("squad").innerHTML=s.mice.map((m,i)=>{
    const hp=clamp(m.hp/m.max_hp*100,0,100);
    return '<button class="row '+(active()===i?"selected":"")+'"><span class="num">'+numberOf(m,i)+'</span><div class="info">'+
      '<div class="line"><b>'+action(i)+'</b><div class="hp"><i><em style="width:'+hp+'%;background:'+(hp<=30?coral:hp<=50?yellow:mint)+'"></em></i>'+m.hp+'</div></div>'+
      '<div class="line"><span>'+esc(m.pos.join(", "))+'</span><span><span class="coin">● '+m.coins+'</span>　Сыр '+m.cheese+'</span></div></div></button>';
  }).join("")||'<p class="soft">Ожидаем новый отряд</p>';
  Array.from($("squad").children).forEach((b,i)=>{if(s.mice[i])b.onclick=()=>selectMouse(i)});
  const field=(name,value)=>'<div class="line">'+name+'<b>'+esc(value)+'</b></div>';
  const i=active(),m=s.mice[i],move=s.actions.find(a=>a.mouse_index===i);
  const exitTxt=s.exits?.length?s.exits.length+" клет.":s.center.hint?"Известен":"Ищем";
  $("detail").innerHTML=m?'<h3>'+title(m,i)+'</h3>'+
    field(s.status==="watch"?"Прошлый ход":"Цель хода",move?.path?.at(-1)?.join(", ")||action(i))+
    field("Скорость",m.speed+" клет./ход")+field("Рывок",m.dash_cooldown?"через "+m.dash_cooldown:"Готов")+
    field("Иммунитет",m.immunity_turns)+field("Предметы",m.equipment.map(x=>labels[x]).join(", ")||"Нет"):
    '<h3>Разведка</h3>'+field("Эвакуация",exitTxt)+field("Центр",zone()?.join(", "))+
    field("Монет на карте",s.resources.filter(r=>r.kind==="coins").length)+field("Ловушек найдено",s.traps.length)+
    field("Видимых шаров",s.balls.length)+(s.ball_speed?field("Скорость шара",s.ball_speed+" клет./ход"):"");
  const problems=(s.moves||[]).filter(a=>a.reason||a.alive===false);
  $("events").innerHTML='<h3>Итоги хода '+(s.turn_no-1)+'</h3>'+problems.map(a=>{
    const num=s.mice.findIndex(m=>m.id===a.mouseId);
    const tag=numbers.has(a.mouseId)?"№"+numbers.get(a.mouseId)+" ":"";
    return '<div class="line"><span>'+tag+(num<0?"Выбыла · ":"")+esc(labels[a.reason]||a.reason||"Потеря")+'</span><span class="soft">'+esc(a.steps??0)+' / '+esc(a.requested??0)+'</span></div>';
  }).join("")+(!problems.length?'<div class="soft">'+(s.moves?.length?"Без прерываний":"Нет результатов")+'</div>':"")+
  '<div class="'+(s.status==="rejected"?"warn":"soft")+'">'+esc(labels[s.status]||"Снимок")+' · '+(s.captured?new Date(s.captured*1000).toLocaleTimeString("ru"):"")+'</div>';
  if(idx>0&&s.turn_no-frames[idx-1]>1){
    $("events").innerHTML+='<div class="warn">Предыдущая запись · ход '+frames[idx-1]+'</div>';
  }
}
function display(s){
  if(!state||s.round_id!==state.round_id){
    selected=null;mode="squad";follow=false;
  }
  // Preserve the number of each survivor when the server shrinks mice[].
  if(!state||s.round_id!==state.round_id||!state.mice.length||
      Math.abs(s.turn_no-state.turn_no)>5||s.mice.length>state.mice.length)numbers.clear();
  s.mice.forEach((m,i)=>{
    const id=mouseId(m,i);
    if(!numbers.has(id))numbers.set(id,numbers.size+1);
  });
  if(!state||s.round_id!==state.round_id||s.turn_no<=state.turn_no||s.turn_no-state.turn_no>5)walks={};
  state=s;
  const trails={};
  s.mice.forEach((m,i)=>{
    const id=mouseId(m,i);
    const prev=walks[id]||[];
    const from=prev.at(-1);
    const jump=from&&Math.hypot(from[0]-m.pos[0],from[1]-m.pos[1])>m.speed+6;
    trails[id]=[...(jump?[]:prev.slice(-11)),m.pos];
  });
  walks=trails;
  if(follow&&active()<0){follow=false;selected=null;mode="squad"}
  seen.clear();
  const put=(p,t)=>seen.set(key(p),t);
  for(const p of s.passable)put(p,"Проход");
  for(const p of s.visible_cells)put(p,"В поле зрения");
  for(const p of s.walked||[])put(p,"Отряд здесь проходил");
  for(const p of s.suspect||[])put(p,"Здесь погибла мышь · тип ловушки неизвестен");
  for(const p of s.walls)put(p,"Стена");
  for(const p of s.spawn_cells)put(p,"Стартовая зона");
  for(const r of s.resources)put(r.pos,(labels[r.kind]||r.kind)+" · ход "+r.last_seen_turn);
  for(const t of s.traps)put(t.pos,(labels[t.kind]||"Ловушка")+(t.active_now?" · активна":" · до "+t.reactivate_turn));
  for(const p of s.danger||[])put(p,"Прогноз пути шара");
  for(const p of s.predicted_balls||[])put(p,"Предполагаемая позиция шара");
  for(const p of s.exits||[])put(p,"Эвакуация");
  for(const m of s.enemies)put(m.pos,"Враг · "+m.hp+" HP · монет "+m.coins);
  s.mice.forEach((m,i)=>put(m.pos,title(m,i)+" · "+m.hp+" HP · "+action(i)+
    (m.immunity_turns?" · иммунитет "+m.immunity_turns:"")));
  $("empty").hidden=true;$("tooltip").hidden=true;reframe();sidebar();draw();timeline();
}
function timeline(){
  $("seek").max=Math.max(0,frames.length-1);$("seek").value=idx;
  $("seek").title="Ход "+(frames[idx]??"—");
  $("seek").setAttribute("aria-valuetext",$("seek").title);
  $("play").disabled=frames.length<2;
  $("first").textContent=frames[0]??"";$("last").textContent=frames.at(-1)??"";
  $("prev").disabled=idx<=0;$("next").disabled=idx>=frames.length-1;
  const live=realtime&&state?.captured&&Date.now()/1000-state.captured<Math.max(6,3*(state.interval||1));
  $("live").classList.toggle("online",!!live);
  $("live").querySelector("span").textContent=live?(state.status==="watch"?"Наблюдение":"В эфире"):realtime?"Снимок":timer?"Повтор":"Пауза";
  $("play").innerHTML=timer?"Ⅱ":'<svg><path d="M7 4v16l13-8Z" fill="currentColor"/></svg>';
}
async function get(url){
  const r=await fetch(url,{cache:"no-store"});if(!r.ok)throw Error(r.status);
  return r.json();
}
async function loadFrame(index){
  const n=++sequence;
  idx=clamp(index,0,Math.max(0,frames.length-1));
  const turn=frames[idx],round=$("round").value;
  const id=round+"/"+turn;
  timeline();
  if(id===loadedKey&&turn!=null)return;
  try{
    const data=await get(turn==null?"/viz_state.json":"/frame?round="+encodeURIComponent(round)+"&turn="+turn);
    if(n!==sequence)return;
    display(data);loadedKey=id;
  }catch(err){
    if(n===sequence){$("empty").hidden=false;console.error(err)}
  }
}
function setRound(round){
  $("round").value=round;
  frames=historyList.find(r=>r[0]===round)?.[1]||[];
}
async function poll(){
  try{
    const list=await get("/history");
    if(list.length){
      const old=$("round").value;
      historyList=list;
      if($("round").length!==list.length||!old)$("round").replaceChildren(...list.map(([r])=>new Option(r,r)));
      if(requested?.has("turn")){
        const start=list.find(([id])=>id===requested.get("round"))||list.at(-1);
        setRound(start[0]);
        const target=frames.indexOf(Number(requested.get("turn")));
        requested=null;
        await jump(target<0?frames.length-1:target);
      }else{
        setRound(realtime?list.at(-1)[0]:old||list.at(-1)[0]);
        if(realtime)await loadFrame(frames.length-1);else timeline();
      }
    }else if(realtime){
      await loadFrame(0);
      if(state)$("round").replaceChildren(new Option(state.round_id,state.round_id));
    }
  }catch(e){$("live").querySelector("span").textContent="Нет связи";$("live").classList.remove("online")}
  finally{setTimeout(poll,1000)}
}
function stop(){
  clearTimeout(timer);timer=null;realtime=false;timeline();
}
function jump(index){
  stop();
  const target=frames[clamp(index,0,frames.length-1)];
  if(target!=null)history.replaceState(null,"","?round="+encodeURIComponent($("round").value)+"&turn="+target);
  return loadFrame(index);
}
function latest(){
  stop();realtime=true;
  history.replaceState(null,"",location.pathname);
  if(historyList.length)setRound(historyList.at(-1)[0]);
  loadFrame(frames.length-1);
}
$("round").onchange=()=>{setRound($("round").value);jump(frames.length-1)};
$("prev").onclick=()=>jump(idx-1);$("next").onclick=()=>jump(idx+1);
$("seek").oninput=e=>jump(Number(e.target.value));
$("latest").onclick=$("live").onclick=latest;
$("play").onclick=()=>{
  if(timer){stop();return}
  if(frames.length<2)return;
  realtime=false;
  const step=async()=>{
    const next=idx>=frames.length-1?0:idx+1;
    timer=-1;await loadFrame(next);
    if(!timer)return;
    if(idx>=frames.length-1){stop();return}
    timer=setTimeout(step,1500/Number($("speed").value));timeline();
  };
  step();
};
function manual(){mode=null;follow=false}
function zoom(factor,x=canvas.clientWidth/2,y=canvas.clientHeight/2){
  manual();const z=clamp(cam.z*factor,.08,66);
  cam.x+=(x-canvas.clientWidth/2)*(1/cam.z-1/z);
  cam.y+=(y-canvas.clientHeight/2)*(1/cam.z-1/z);
  cam.z=z;draw();
}
$("plus").onclick=()=>zoom(1.5);$("minus").onclick=()=>zoom(1/1.5);
$("fit").onclick=()=>fit("squad");
$("follow").onclick=()=>{
  if(follow){manual();draw()}
  else if(state?.mice.length)selectMouse(Math.max(0,active()));
};
document.querySelectorAll("[data-fit]").forEach(b=>b.onclick=()=>fit(b.dataset.fit));
canvas.onwheel=e=>{e.preventDefault();zoom(Math.exp(-e.deltaY*.0016),e.offsetX,e.offsetY)};
canvas.onpointerdown=e=>{
  $("checks").hidden=true;$("tooltip").hidden=true;
  pointer=[e.offsetX,e.offsetY,cam.x,cam.y];canvas.setPointerCapture(e.pointerId);
};
function worldPoint(x,y){
  return [cam.x+(x-canvas.clientWidth/2)/cam.z,cam.y+(y-canvas.clientHeight/2)/cam.z];
}
canvas.onpointermove=e=>{
  const x=e.offsetX,y=e.offsetY;
  if(pointer){
    if(Math.hypot(x-pointer[0],y-pointer[1])<3)return;
    manual();cam.x=pointer[2]-(x-pointer[0])/cam.z;cam.y=pointer[3]-(y-pointer[1])/cam.z;draw();return;
  }
  const p=worldPoint(x,y).map(Math.round),t=$("tooltip");
  t.textContent=p.join(", ")+" · "+(seen.get(key(p))||"Не разведано");
  t.hidden=false;t.style.left=clamp(x+16,4,canvas.clientWidth-t.offsetWidth-6)+"px";
  t.style.top=(y<62?y+14:y-54)+"px";
};
canvas.onpointerleave=()=>$("tooltip").hidden=true;
canvas.onpointercancel=()=>pointer=null;
canvas.onpointerup=e=>{
  if(pointer&&state&&Math.hypot(e.offsetX-pointer[0],e.offsetY-pointer[1])<4){
    const [x,y]=worldPoint(e.offsetX,e.offsetY);
    const i=state.mice.findIndex(m=>Math.hypot(m.pos[0]-x,m.pos[1]-y)<Math.max(.6,8/cam.z));
    if(i>=0)selectMouse(i);else{selected=null;follow=false;sidebar();draw()}
  }
  pointer=null;
};
mini.onclick=e=>{
  if(!miniCam)return;
  manual();cam.x=miniCam.x+(e.offsetX-mini.clientWidth/2)/miniCam.z;
  cam.y=miniCam.y+(e.offsetY-mini.clientHeight/2)/miniCam.z;
  cam.z=Math.max(cam.z,6);draw();
};
$("save").onclick=()=>{
  if(!state)return;
  const a=document.createElement("a");a.download="arena-"+state.round_id+"-"+state.turn_no+".png";
  a.href=canvas.toDataURL("image/png");a.click();
};
document.addEventListener("keydown",e=>{
  if(e.target.tagName==="SELECT"||e.target.tagName==="INPUT")return;
  if(e.key==="ArrowLeft")jump(idx-1);
  if(e.key==="ArrowRight")jump(idx+1);
  if(e.key===" "){e.preventDefault();$("play").click()}
  if(["1","2","3","4"].includes(e.key))fit(["squad","known","world","exit"][+e.key-1]);
});
new ResizeObserver(()=>{reframe();draw()}).observe(canvas);
poll();
