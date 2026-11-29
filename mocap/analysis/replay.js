'use strict';
const data = window.flightData;
const byId = id => document.getElementById(id);
const scene = byId('scene');
const ctx = scene.getContext('2d');
const seek = byId('seek');
const speed = byId('speed');
const play = byId('play');
const cyan = '#5de4fa';
const gold = '#ffca75';
const tileColors = ['#ff8193', '#88e98e', '#c6a3ff', '#6eb7ff'];
const extraTileColors = ['#ffb565', '#67eadb'];
let showTiles = true;
let showMap = true;
let showObstacles = false;
let projectVideos = false;
let showSection = false;
const sectionColor = '#ffe27c';
const obstacleHeight = 2;
// arena footprints in image pixels
const obstacleFootprints = [
  [[320,280],[400,280],[400,800],[320,800]],
  [[600,0],[680,0],[680,441],[600,441]],
  Array.from({length:24}, (_, i) => {
    const angle = i * Math.PI / 12;
    return [880+40*Math.cos(angle),680+40*Math.sin(angle)];
  })
];
const arenaImage = new Image();
arenaImage.addEventListener('load', () => { needsDraw = true; });
arenaImage.src = 'arena-floor.png';
const cameraColors = ['#c2b5ff', '#e1b7f0', '#aabfff'];
const cameras = cameraColors.map((_, i) => data.cameraRows.filter(row => row[1] === 'ABC'[i]));
let time = 0;
let running = false;
let lastClock;
let azimuth = -.7;
let tilt = .62;
let zoom = 1;
let needsDraw = true;
let panMode = false;
let panX = 0;
let panY = 0;
seek.max = data.duration;

const feeds = data.files.map((filename, i) => {
  const panel = document.createElement('section');
  panel.className = 'card feed';
  panel.innerHTML = '<div class="feed-head"><h2></h2><small></small></div><canvas width="480" height="270"></canvas><video muted playsinline preload="auto"></video>';
  panel.querySelector('h2').textContent = 'Camera ' + 'ABC'[i];
  const label = panel.querySelector('small');
  const video = panel.querySelector('video');
  const canvas = panel.querySelector('canvas');
  const context = canvas.getContext('2d');
  canvas.setAttribute('aria-label', 'Camera ' + 'ABC'[i] + ' with drone tracking square');
  video.src = '../' + encodeURIComponent(filename);
  video.addEventListener('loadeddata', () => { sync(true); needsDraw = true; });
  video.addEventListener('seeked', () => { needsDraw = true; });
  video.addEventListener('error', () => { needsDraw = true; });
  byId('feeds').append(panel);
  return {video, context, label};
});

function interpolate(rows, t, valueOffset, dimensions, maxGap) {
  if (!rows.length || t < rows[0][0] - .001 || t > rows.at(-1)[0] + .001) return null;
  let low = 0;
  let high = rows.length - 1;
  while (low < high) {
    const mid = Math.floor((low + high) / 2);
    if (rows[mid][0] < t) low = mid + 1;
    else high = mid;
  }
  const right = rows[low];
  const left = rows[Math.max(0, low - 1)];
  if (Math.abs(right[0] - t) < .001) return right.slice(valueOffset, valueOffset + dimensions);
  if (right[0] - left[0] > maxGap || right === left) return null;
  const fraction = (t - left[0]) / (right[0] - left[0]);
  return Array.from({length: dimensions}, (_, j) =>
    left[valueOffset + j] + fraction * (right[valueOffset + j] - left[valueOffset + j]));
}

function floorSample(i) {
  const samples = data.floorGuides[i];
  const right = samples.findIndex(row => row[0] >= time);
  const a = samples[right < 0 ? samples.length-1 : Math.max(0, right-1)];
  const b = samples[right < 0 ? samples.length-1 : right];
  if (time < samples[0][0]-.51 || time > samples.at(-1)[0]+.51 || b[0]-a[0]>1.51) return null;
  const w = a === b ? 0 : Math.max(0, (time-a[0])/(b[0]-a[0]));
  const polygons = a[1].map((tile, index) => {
    const next = b[1][index];
    return tile && next ? tile.map(([x, y], corner) => [
      x + w*(next[corner][0]-x), y + w*(next[corner][1]-y)
    ]) : null;
  });
  const camera = a[2].map((row, i) => row.map((value,j) => value+w*(b[2][i][j]-value)));
  return {polygons, camera};
}

function drawFace(context, points, fill, stroke) {
  if (points.length < 3) return;
  context.beginPath();
  points.forEach(([x,y], i) => i ? context.lineTo(x,y) : context.moveTo(x,y));
  context.closePath();
  if (fill) {
    context.fillStyle = fill;
    context.fill();
  }
  if (stroke) {
    context.strokeStyle = stroke;
    context.lineWidth = 1;
    context.stroke();
  }
}

const [mapOrigin,mapRight,mapBottom] = data.arenaCorners;
const arenaBoundary = [mapOrigin,mapRight,mapRight.map((value,i)=>value+mapBottom[i]-mapOrigin[i]),mapBottom];
const obstacleBases = obstacleFootprints.map(footprint => footprint.map(([u,v]) =>
  [0,1].map(i => mapOrigin[i]+(mapRight[i]-mapOrigin[i])*u/1000+
    (mapBottom[i]-mapOrigin[i])*v/800).concat(0)));
const obstacleFaces = obstacleBases.flatMap(base => {
  const top = base.map(([x,y]) => [x,y,obstacleHeight]);
  const sides = base.map((point,i) => {
    const j=(i+1)%base.length;
    return {polygon:[point,base[j],top[j],top[i]], color:base.length>4 ? '#6381a0' : i%2 ? '#394d68' : '#465f7d',
      outline:base.length<=4};
  });
  return [...sides,{polygon:top,color:'#708aa8',outline:true}];
});

function sectionAt(position) {
  const z=position?.[2];
  if (!showSection || z==null || z<0 || z>obstacleHeight) return [];
  return obstacleBases.map(base => base.map(([x,y]) => [x,y,z]));
}

function projectMapToVideo(context, camera, lens) {
  const toCamera = point => camera.map(row => row[3]+point.reduce((sum,v,i)=>sum+v*row[i],0));
  const near = .10;
  function pixel([x,y,z]) {
    const u = x/z, v = y/z;
    if (!lens) return [u,v];
    const [focal,k1,cx=240,cy=135,k2=0] = lens;
    const dx=u-cx, dy=v-cy;
    const radiusSquared = Math.min(2.5,(dx*dx+dy*dy)/(focal*focal));
    const scale=1+k1*radiusSquared+k2*radiusSquared*radiusSquared;
    return [cx+dx*scale,cy+dy*scale];
  }
  function toScreen(vertices) {
    const clipped = [];
    vertices.forEach((point,i) => {
      const previous = vertices[(i+vertices.length-1)%vertices.length];
      if ((point[2]>=near) !== (previous[2]>=near)) {
        const w = (near-previous[2])/(point[2]-previous[2]);
        clipped.push(previous.map((v,k)=>v+w*(point[k]-v)));
      }
      if (point[2]>=near) clipped.push(point);
    });
    return clipped.map(pixel);
  }
  drawFace(context,toScreen(arenaBoundary.map(toCamera)),null,'#aadcffbf');
  const projected = obstacleFaces.map(({polygon,color,outline}) => {
    const cameraPoints = polygon.map(toCamera);
    return {screen:toScreen(cameraPoints),color,outline,
      depth:cameraPoints.reduce((sum,p)=>sum+p[2],0)/cameraPoints.length};
  });
  projected.sort((a,b)=>b.depth-a.depth);
  for (const face of projected) drawFace(context,face.screen,face.color+'28',face.outline ? '#aadcff78' : null);

  function segment(a,b,color,width,dash=[]) {
    const start=toCamera(a), end=toCamera(b);
    if (start[2]<near && end[2]<near) return;
    const clip=(p,q) => p[2]>=near ? p : p.map((v,i)=>v+(q[i]-v)*(near-p[2])/(q[2]-p[2]));
    const left=clip(start,end), right=clip(end,start);
    // subdivide segments for lens distortion
    const count=Math.max(1,Math.min(30,Math.ceil(Math.hypot(...a.map((v,i)=>v-b[i]))*12)));
    context.beginPath();
    for (let i=0;i<=count;i++) {
      const [x,y]=pixel(left.map((v,k)=>v+(right[k]-v)*i/count));
      if (i) context.lineTo(x,y);
      else context.moveTo(x,y);
    }
    context.strokeStyle=color;
    context.lineWidth=width;
    context.setLineDash(dash);
    context.stroke();
    context.setLineDash([]);
  }
  const path = data.flight;
  for (let i=1;i<data.plan.length;i++) segment(data.plan[i-1],data.plan[i],gold,1.6,[5,4]);
  for (let i=1;i<path.length;i++) {
    const a=path[i-1], b=path[i];
    if (b[0]-a[0]>.26) continue;
    segment(a.slice(1,4),b.slice(1,4),cyan+(b[0]<=time ? 'ff' : '60'),1.8);
  }
  const position = interpolate(path,time,1,3,.26);
  for (const polygon of sectionAt(position)) {
    drawFace(context,toScreen(polygon.map(toCamera)),'#ffe27c40',sectionColor);
  }
  if (position) {
    const q = toCamera(position);
    if (q[2] < near) return;
    const [x,y] = pixel(q);
    context.beginPath();
    context.arc(x,y,3.5,0,Math.PI*2);
    context.strokeStyle = cyan;
    context.lineWidth = 1.3;
    context.stroke();
  }
}

function outlineTiles(context, polygons, project) {
  polygons.forEach((polygon, i) => {
    if (!polygon) return;
    const points = polygon.map(project);
    const color = i < 4 ? tileColors[i] : extraTileColors[Math.floor((i-4)/4)];
    context.beginPath();
    points.forEach(([x,y], j) => j ? context.lineTo(x,y) : context.moveTo(x,y));
    context.closePath();
    context.strokeStyle = '#091620';
    context.lineWidth = 4;
    context.stroke();
    context.strokeStyle = color;
    context.lineWidth = 2;
    context.stroke();
    const x = points.reduce((sum,p) => sum+p[0],0)/points.length;
    const y = points.reduce((sum,p) => sum+p[1],0)/points.length;
    context.font = 'bold 12px system-ui';
    context.textAlign = 'center';
    context.strokeStyle = '#091620';
    context.lineWidth = 3;
    context.strokeText(String(i+1),x,y+4);
    context.fillStyle = color;
    context.fillText(String(i+1),x,y+4);
    context.textAlign = 'left';
  });
}

function renderVideo(feed, i) {
  const {video, context, label} = feed;
  const source = time + data.offsets[i];
  context.fillStyle = '#080d13';
  context.fillRect(0, 0, 480, 270);
  let status = '';
  if (video.error) status = 'Video could not be loaded';
  else if (Number.isFinite(video.duration) && source >= video.duration) status = 'Recording ended';
  else if (video.readyState < 2) status = 'Loading video';
  if (status) {
    context.font = '15px system-ui';
    context.fillStyle = '#aebed2';
    context.textAlign = 'center';
    context.fillText(status, 240, 139);
    label.textContent = status;
    return;
  }
  context.save();
  if (i < 2 && video.videoWidth < video.videoHeight) {
    context.translate(0, 270);
    context.rotate(-Math.PI / 2);
    context.drawImage(video, 0, 0, 270, 480);
  } else {
    context.drawImage(video, 0, 0, 480, 270);
  }
  context.restore();
  const guide = (showTiles || projectVideos) ? floorSample(i) : null;
  if (guide && Math.abs(video.currentTime-source) <= .16) {
    if (projectVideos) projectMapToVideo(context, guide.camera, data.lenses[i]);
    if (showTiles) outlineTiles(context, guide.polygons, p => p);
  }
  const displayedTime = Math.abs(video.currentTime-source) <= .18 ? video.currentTime : source;
  let center;
  for (const run of data.tracks[i]) {
    center = interpolate(run, displayedTime, 1, 2, 1.51);
    if (center) break;
  }
  label.textContent = source.toFixed(2) + ' s source' + (projectVideos && !guide ? ' · No camera pose' : '');
  if (!center || Math.abs(video.currentTime - source) > .25) return;
  const side = i === 2 && source < 27 ? 29 : 22;
  context.strokeStyle = '#091620';
  context.lineWidth = 4;
  context.strokeRect(center[0] - side / 2, center[1] - side / 2, side, side);
  context.strokeStyle = cyan;
  context.lineWidth = 1.8;
  context.strokeRect(center[0] - side / 2, center[1] - side / 2, side, side);
}

const world = [...data.flight.map(row => row.slice(1, 4)), ...data.plan,
  ...arenaBoundary, ...data.tiles.flat(),
  ...cameras.flatMap(rows => rows.map(row => row.slice(2, 5)))];
const limits = [0, 1].map(axis => [
  Math.floor(Math.min(...world.map(p => p[axis]))),
  Math.ceil(Math.max(...world.map(p => p[axis])))
]);
const middle = limits.map(([a, b]) => (a + b) / 2);
const diameter = Math.max(...limits.map(([a,b]) => b-a)) + 1.7;

function renderScene() {
  const bounds = scene.getBoundingClientRect();
  const width = bounds.width;
  const height = bounds.height;
  const density = Math.min(devicePixelRatio || 1, 2);
  const w = Math.round(width * density);
  const h = Math.round(height * density);
  if (scene.width !== w || scene.height !== h) {
    scene.width = w;
    scene.height = h;
  }
  ctx.setTransform(density, 0, 0, density, 0, 0);
  ctx.clearRect(0, 0, width, height);
  const scale = Math.min(width, height) / diameter * zoom;
  const c = Math.cos(azimuth), s = Math.sin(azimuth);
  function project([x, y, z]) {
    x -= middle[0];
    y -= middle[1];
    return [width / 2 + panX + scale * (c*x - s*y),
      height * .55 + panY + scale * ((s*x + c*y)*Math.sin(tilt) - z*Math.cos(tilt))];
  }
  function line(points, color, weight, dash = []) {
    ctx.beginPath();
    ctx.strokeStyle = color;
    ctx.lineWidth = weight;
    ctx.setLineDash(dash);
    points.forEach((point, i) => {
      const [x, y] = project(point);
      if (i) ctx.lineTo(x, y);
      else ctx.moveTo(x, y);
    });
    ctx.stroke();
    ctx.setLineDash([]);
  }
  function label(point, text, color, radius = 0) {
    const [x,y] = project(point);
    ctx.fillStyle = color;
    if (radius) {
      ctx.beginPath();
      ctx.arc(x, y, radius, 0, Math.PI*2);
      ctx.fill();
    }
    ctx.font = '12px system-ui';
    ctx.textAlign = 'left';
    if (text) ctx.fillText(text, x + 7, y - 4);
  }
  if (showMap && arenaImage.complete && arenaImage.naturalWidth) {
    const [topLeft, topRight, bottomLeft] = data.arenaCorners.map(project);
    const [x, y] = topLeft;
    ctx.save();
    ctx.transform(topRight[0]-x, topRight[1]-y, bottomLeft[0]-x, bottomLeft[1]-y, x, y);
    ctx.drawImage(arenaImage, 0, 0, 1, 1);
    ctx.restore();
    line([...arenaBoundary,arenaBoundary[0]], '#708ba9', 1.1);
  }
  const [[xmin,xmax],[ymin,ymax]] = limits;
  for (let x = xmin; x <= xmax; x++) {
    line([[x,ymin,0],[x,ymax,0]], '#26384c', 1);
    label([x,ymax,0], x, '#8299b0');
  }
  for (let y = ymin; y <= ymax; y++) {
    line([[xmin,y,0],[xmax,y,0]], '#26384c', 1);
    label([xmax,y,0], y, '#8299b0');
  }
  const corner = [xmin,ymin,0];
  line([corner,[xmin,ymin,2]], '#658197', 1);
  label([xmin,ymin,2], 'Z', '#aebed2');
  label([xmax,ymax+.45,0], 'X', '#aebed2');
  label([xmax+.45,ymax,0], 'Y', '#aebed2');
  if (showObstacles) {
    const depth = ([x,y,z]) => (s*x+c*y)*Math.cos(tilt)+z*Math.sin(tilt);
    const faces = obstacleFaces.map(face => ({
      ...face, depth:face.polygon.reduce((sum,p)=>sum+depth(p),0)/face.polygon.length
    })).sort((a,b)=>a.depth-b.depth);
    for (const face of faces) drawFace(ctx,face.polygon.map(project),face.color,face.outline ? '#849ab4' : null);
  }
  if (showTiles) outlineTiles(ctx, data.tiles, project);
  line(data.plan, gold, 2.5, [7,5]);
  data.plan.forEach((p,i) => label(p, i === 0 ? 'Start' : i === data.plan.length-1 ? 'Goal' : '', gold, 3));
  const path = data.flight;
  for (let i = 1; i < path.length; i++) {
    const a = path[i-1];
    const b = path[i];
    if (b[0] - a[0] > .26) continue;
    const color = b[0] <= time ? cyan : '#3c7f94';
    line([a.slice(1,4), b.slice(1,4)], color, 2.6);
  }
  const points = interpolate(path,time,1,3,.26);
  const sections = sectionAt(points);
  for (const polygon of sections) {
    drawFace(ctx,polygon.map(project),'#ffe27c55',sectionColor);
    line([...polygon,polygon[0]],sectionColor,2);
  }
  if (sections.length) {
    ctx.fillStyle = sectionColor;
    ctx.font = '12px system-ui';
    ctx.fillText('Obstacle section at ' + points[2].toFixed(2) + ' m',15,41);
  }
  if (points) {
    line([[...points.slice(0,2),0], points], cyan+'80', 1, [3,3]);
    label(points, '', cyan, 7);
  }
  for (let i=0; i<cameras.length; i++) {
    const rows = cameras[i];
    const point = interpolate(rows,time,2,3,1.51);
    if (!point) continue;
    const color = cameraColors[i];
    const history = rows.filter(row => row[0] >= 0 && row[0] <= time);
    for (let k=1;k<history.length;k++) {
      if (history[k][0] - history[k-1][0] <= .51) {
        line([history[k-1].slice(2,5), history[k].slice(2,5)], color+'55', 1);
      }
    }
    line([[...point.slice(0,2),0], point], color+'77', 1, [3,4]);
    label(point, 'Camera ' + 'ABC'[i], color, 4);
  }
  byId('position').textContent = points ? 'XYZ ' + points.map(v => v.toFixed(2)).join(', ') + ' m' : 'Position unavailable';
}

function sync(force = false) {
  feeds.forEach(({video}, i) => {
    const target = time + data.offsets[i];
    if (!Number.isFinite(video.duration)) return;
    if (target >= video.duration) {
      video.pause();
      return;
    }
    if ((force || Math.abs(video.currentTime - target) > .12) && Math.abs(video.currentTime - target) > .018) {
      video.currentTime = target;
    }
    video.playbackRate = Number(speed.value);
    if (running && video.paused) video.play().catch(() => {});
    if (!running && !video.paused) video.pause();
  });
}

function setRunning(value) {
  if (value && time >= data.duration) time = 0;
  running = value;
  play.textContent = running ? 'Pause' : 'Play';
  lastClock = undefined;
  sync(true);
  needsDraw = true;
}

function animate(clock) {
  if (running) {
    if (lastClock !== undefined) time = Math.min(data.duration, time + (clock-lastClock)*Number(speed.value)/1000);
    lastClock = clock;
    if (time >= data.duration) setRunning(false);
    sync();
    needsDraw = true;
  }
  if (needsDraw) {
    seek.value = time;
    byId('time').textContent = time.toFixed(2) + ' s';
    renderScene();
    feeds.forEach(renderVideo);
    needsDraw = false;
  }
  requestAnimationFrame(animate);
}

play.addEventListener('click', () => setRunning(!running));
seek.addEventListener('input', () => { time = Number(seek.value); sync(true); needsDraw = true; });
speed.addEventListener('change', () => sync());
byId('top').onclick = () => { tilt = Math.PI / 2; azimuth = 0; needsDraw = true; };
byId('reset').onclick = () => {
  azimuth = -.7;
  tilt = .62;
  zoom = 1;
  panX = 0;
  panY = 0;
  needsDraw = true;
};
byId('section').onclick = () => {
  showSection = !showSection;
  byId('section').setAttribute('aria-pressed', String(showSection));
  byId('section').textContent = showSection ? 'Hide section' : 'Altitude section';
  needsDraw = true;
};
byId('obstacles').onclick = () => {
  showObstacles = !showObstacles;
  byId('obstacles').textContent = showObstacles ? 'Flatten obstacles' : 'Raise obstacles';
  byId('obstacles').setAttribute('aria-pressed', String(showObstacles));
  needsDraw = true;
};
byId('video-map').onclick = () => {
  projectVideos = !projectVideos;
  byId('video-map').textContent = projectVideos ? 'Hide video projection' : 'Project on videos';
  byId('video-map').setAttribute('aria-pressed', String(projectVideos));
  needsDraw = true;
};
byId('map').onclick = () => {
  showMap = !showMap;
  byId('map').textContent = showMap ? 'Hide map' : 'Show map';
  byId('map').setAttribute('aria-pressed', String(showMap));
  needsDraw = true;
};
byId('tiles').onclick = () => {
  showTiles = !showTiles;
  byId('tiles').textContent = showTiles ? 'Hide tiles' : 'Show tiles';
  byId('tiles').setAttribute('aria-pressed', String(showTiles));
  byId('extra-tile-legend').hidden = !showTiles;
  needsDraw = true;
};
byId('pan').onclick = () => {
  panMode = !panMode;
  byId('pan').setAttribute('aria-pressed', String(panMode));
  scene.style.cursor = panMode ? 'move' : '';
};
let pointer;
scene.addEventListener('pointerdown', e => {
  if (pointer || ![0,1,2].includes(e.button)) return;
  e.preventDefault();
  scene.focus({preventScroll:true});
  pointer = {id:e.pointerId, x:e.clientX, y:e.clientY, pan:e.button !== 0};
  scene.setPointerCapture(e.pointerId);
});
scene.addEventListener('contextmenu', e => e.preventDefault());
scene.addEventListener('pointermove', e => {
  if (pointer?.id !== e.pointerId) return;
  const dx = e.clientX - pointer.x;
  const dy = e.clientY - pointer.y;
  if (panMode || pointer.pan || e.shiftKey) {
    panX += dx;
    panY += dy;
  } else {
    azimuth += dx * .008;
    tilt = Math.max(.08, Math.min(Math.PI/2, tilt + dy * .008));
  }
  pointer.x = e.clientX;
  pointer.y = e.clientY;
  needsDraw = true;
});
['pointerup','pointercancel','lostpointercapture'].forEach(name =>
  scene.addEventListener(name, e => { if (pointer?.id === e.pointerId) pointer = undefined; }));
scene.addEventListener('wheel', e => {
  e.preventDefault();
  zoom = Math.min(4,Math.max(.5,zoom*Math.exp(-e.deltaY*.001)));
  needsDraw = true;
}, {passive:false});
scene.addEventListener('keydown', e => {
  if (!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].includes(e.key)) return;
  e.preventDefault();
  const dx = Number(e.key === 'ArrowRight') - Number(e.key === 'ArrowLeft');
  const dy = Number(e.key === 'ArrowDown') - Number(e.key === 'ArrowUp');
  if (panMode || e.shiftKey) {
    panX += 25 * dx;
    panY += 25 * dy;
  } else {
    azimuth += .15 * dx;
    tilt = Math.min(Math.PI/2, Math.max(.08, tilt - .1 * dy));
  }
  needsDraw = true;
});
new ResizeObserver(() => { needsDraw = true; }).observe(scene);
requestAnimationFrame(animate);
