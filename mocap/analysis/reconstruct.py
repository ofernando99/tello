from pathlib import Path
import sys,cv2 as cv,numpy as np
analysis_dir=Path(__file__).resolve().parent
video_files=sorted(analysis_dir.parent.glob('*.mp4'))
side=.507
size=(480,270)
reference_times=[15,10,12]
central=[
 [(246,232),(214,223),(235,210.5),(262,219.5)],
 [(254,228.5),(207,249.5),(169,226.5),(214,209.5)],
 [(260.5,219),(311.5,208.5),(342.5,255),(280,269.5)]]
outer=[
 [(191,238),(222,250),(250,203),(275,209),(209,205),(191,215),(294,229),(280,243)],
 [(114,245),(152,270),(302,251),(254,270),(292,211),(251,196),(181,193),(136,207)],
 [(249,184),(290,177),(357,198),(398,245),(207,229),(211,269)]]
def getframe(cap,i):
 ok,frame=cap.read()
 if not ok:return None
 if i<2:frame=cv.rotate(frame,cv.ROTATE_90_COUNTERCLOCKWISE)
 return cv.resize(frame,size,interpolation=cv.INTER_AREA)
def at(cap,i,t):
 cap.set(cv.CAP_PROP_POS_MSEC,1000*t)
 return getframe(cap,i)
def warp(h,xy):
 return cv.perspectiveTransform(np.asarray(xy,np.float64).reshape(1,-1,2),h)[0]
# camera c floor landmarks in upright frames
c_world=np.array([(0,0),(1,0),(1,-1),(0,-1),(0,1),(1,1),(2,0),(2,-1),(-1,0)],np.float32)*side
c_pixels=np.array([(260.5,219.5),(312.5,209),(343,259),(280.5,274),
                  (248.5,185),(290.5,177.5),(358.5,201.5),(398.5,243.5),(207,229.5)],np.float32)

def calibration_marks(i):
 if i==2:
  return c_world,c_pixels
 unit_square=np.array([(0,0),(1,0),(1,-1),(0,-1)],np.float32)
 guide=cv.getPerspectiveTransform(unit_square,np.array(central[i],np.float32))
 pixels=np.array(central[i]+outer[i],np.float32)
 tiles=np.rint(warp(np.linalg.inv(guide),pixels)).astype(np.float32)
 return tiles*side,pixels

def fit_lens(i):
 world,pixels=calibration_marks(i)
 xyz=np.c_[world,np.zeros(len(world),np.float32)]
 focal=float([261,480,213][i])
 guess=np.array([[focal,0,240],[0,focal,135],[0,0,1]])
 common=(cv.CALIB_USE_INTRINSIC_GUESS|cv.CALIB_FIX_ASPECT_RATIO|
         cv.CALIB_ZERO_TANGENT_DIST|cv.CALIB_FIX_K2|cv.CALIB_FIX_K3)
 flags=common|cv.CALIB_FIX_PRINCIPAL_POINT
 if i!=2:
  flags|=cv.CALIB_FIX_K1
 _,matrix,distortion,_,_=cv.calibrateCamera([xyz],[pixels],size,guess,None,flags=flags)
 return matrix,distortion

def undistort_pixels(points,lens):
 intrinsics,dist=lens
 shape=np.shape(points)
 return cv.undistortPoints(np.asarray(points,np.float64).reshape(-1,1,2),intrinsics,dist,P=intrinsics).reshape(shape)

def distort_pixels(points,lens):
 intrinsics,dist=lens
 delta=points-intrinsics[:2,2]
 r2=np.sum((delta/intrinsics[0,0])**2,axis=-1,keepdims=True)
 return intrinsics[:2,2]+delta*(1+dist[0,0]*r2)

def floor_reference(i):
 base=np.array([(0,0),(1,0),(1,-1),(0,-1)],np.float32)
 h=cv.getPerspectiveTransform(base,np.array(central[i],np.float32))
 uv=np.array(central[i]+outer[i])
 xy=warp(np.linalg.inv(h),uv)

 keep=(abs(xy-np.rint(xy)).max(axis=1)<.32)
 xy=np.rint(xy[keep])*side
 return cv.findHomography(xy,uv[keep])[0]

import csv
import json
import math

start=[0.17,0.17,9.67]
duration=40.9

def marked_tracks(i):
 name='abc'[i]
 return [np.loadtxt(group.splitlines(),ndmin=2) for group in
         (analysis_dir/f'camera-{name}.txt').read_text().strip().split('\n\n')]

def observed(tracks,t):
 for segment in tracks:
  if segment[0,0]-1e-6 <= t <= segment[-1,0]+1e-6:
   return np.array([np.interp(t,segment[:,0],segment[:,axis]) for axis in (1,2)])
 return None

def feature_mask(i,t):
 mask=np.zeros(size[::-1],np.uint8)
 polygon=[
  [(0,201),(160,174),(270,174),(480,217),(480,270),(0,270)],
  [(0,177),(130,161),(205,167),(290,139),(480,149),(480,270),(0,270)],
  [(0,136),(320,111),(480,110),(480,270),(0,270)]
 ][i]
 if i==1 and t>=27:
  polygon=[(0,145),(160,132),(300,140),(345,160),(325,270),(0,270)]
 cv.fillPoly(mask,[np.array(polygon,np.int32)],255)
 return mask

# extra floor groups used for registration
supplemental_marks=[
 (np.array([(6,-1),(5,-1),(5,0),(6,0),(7,-1),(7,0),(6,1),(5,1)]),
  np.array([(133,186.5),(150,191.5),(130,197),(116,191.5),
            (125,181.5),(102,186.5),(90,199),(104,205)])),
 (np.array([(-5,-1),(-5,0),(-4,0),(-4,-1),(-5,-2),(-4,-2),
            (-6,-1),(-6,0),(-5,1),(-4,1),(-3,0),(-3,-1)]),
  np.array([(359,159),(393,169),(376,177),(337,166),(330,151.5),(306,157),
            (381,153),(414,161),(436,180),(418,189),(351,186),(316,177)])),
 (np.array([(5,1),(6,1),(5,0),(4,0)]),
  np.array([(433,155),(462,150),(474,178),(438,186)]))
]

def supplemental_landmarks(poses,lenses):
 offsets=[]
 for i,(grid,pixels) in enumerate(supplemental_marks):
  matrix,_=camera_at(poses[i],reference_times[i])
  floor=warp(np.linalg.inv(matrix[:,[0,1,3]]),undistort_pixels(pixels,lenses[i]))
  offsets.append(np.median(floor-grid*side,axis=0))
 shared=(offsets[0]+offsets[2])/2
 translations=[shared,offsets[1],shared]
 return [(grid*side+translations[i],pixels)
         for i,(grid,pixels) in enumerate(supplemental_marks)]

def register(i,lens=None,supplemental=None):
 cap=cv.VideoCapture(str(video_files[i]))
 times=np.arange(0,(cap.get(cv.CAP_PROP_FRAME_COUNT)-1)/30,.5)
 sift=cv.SIFT_create(nfeatures=1400,contrastThreshold=.009)
 features=[]
 for t in times:
  gray=cv.cvtColor(at(cap,i,t),cv.COLOR_BGR2GRAY)
  kp,desc=sift.detectAndCompute(gray,feature_mask(i,t))
  points=np.array([k.pt for k in kp])
  if lens is not None and len(points): points=undistort_pixels(points,lens)
  features.append((points,desc))
 match=cv.BFMatcher()
 world,pixels=calibration_marks(i)
 if supplemental is not None:
  world=np.vstack((world,supplemental[0]))
  pixels=np.vstack((pixels,supplemental[1]))
 reference=floor_reference(i) if lens is None else cv.findHomography(world,undistort_pixels(pixels,lens))[0]
 transforms={int(reference_times[i]*2):(reference,100)}
 for direction in (-1,1):
  for j in range(int(reference_times[i]*2)+direction, len(times) if direction==1 else -1,direction):
   dst,ds=features[j]
   previous=[int(reference_times[i]*2),j-direction*8,j-direction*4,j-direction*2,j-direction]
   for k in dict.fromkeys(previous):
    if k not in transforms: continue
    src,ss=features[k]
    pairs=[(a.queryIdx,a.trainIdx) for result in match.knnMatch(ss,ds,k=2)
           if len(result)==2 for a,b in [result] if a.distance < .75*b.distance]
    if len(pairs)<9:continue
    a,b=np.array(pairs).T
    h,mask=cv.findHomography(src[a],dst[b],cv.RANSAC,1.8)
    if h is None or mask.sum()<8:continue
    inliers=src[a][mask.ravel()!=0]
    affine=cv.estimateAffinePartial2D(src[a],dst[b],ransacReprojThreshold=1.8)[0]
    if affine is None: continue
    if mask.sum()<20 or np.ptp(inliers[:,0])<100 or np.ptp(inliers[:,1])<35:
     h=np.vstack((affine,[0,0,1]))
    trial=h@transforms[k][0]
    if not np.isfinite(trial).all():continue
    transforms[j]=(trial,int(mask.sum()))
    break
 poses=[]
 ref=transforms[int(reference_times[i]*2)][0]
 u0=np.array([240,135])
 v1=ref[:2,0]-u0*ref[2,0]
 v2=ref[:2,1]-u0*ref[2,1]
 denom=ref[2,0]*ref[2,1]
 focal_sq=-np.dot(v1,v2)/denom
 focal=math.sqrt(focal_sq) if 150**2<focal_sq<650**2 else [275,470,340][i]
 intrinsics=np.array([[focal,0,240],[0,focal,135],[0,0,1]]) if lens is None else lens[0]
 focal=intrinsics[0,0]
 print('camera',i,'focal',round(focal),'registered',len(transforms),'/',len(times),flush=True)
 late=[]
 if i==1:
  reference=[(359.3,159.3),(394,168),(376,176.7),(332.3,166),(382,152.7),(414.3,160.3),(437.3,179.7),(417.7,189.3),(471.7,181)]
  xy=warp(np.linalg.inv(ref),reference)
  if supplemental is not None:
   secondary=[0,1,2,3,6,7,8,9]
   xy[:8]=supplemental[0][secondary]
  xyz=np.c_[xy,np.zeros(len(xy))]
  for image_points in [[(50,134.7),(92,140),(67,150),(26,146),(71,126),(107,130),(127,144),(111,155),(158,140)],[(28,121),(69,124),(46,137),(2,133),(47,111),(86,113),(108,128),(91,140),(140,123)]]:
   ok,rv,tv=cv.solvePnP(xyz,np.array(image_points,np.float64),intrinsics,None)
   late.append((rv.ravel(),tv.ravel()))
 for j,t in enumerate(times):
  if late and t>=35:
   w=np.clip((t-35)/5,0,1)
   rv,translation=[(1-w)*late[0][q]+w*late[1][q] for q in (0,1)]
   rotation=cv.Rodrigues(rv)[0]
   poses.append((float(t),intrinsics@np.column_stack((rotation,translation)),-rotation.T@translation,0))
   continue
  if j not in transforms: continue
  h,n=transforms[j]
  if lens is not None:
   xyz=np.c_[world,np.zeros(len(world))]
   image_points=warp(h,world) if t!=reference_times[i] else undistort_pixels(pixels,lens)
   if not np.isfinite(image_points).all(): continue
   try:
    ok,rv,translation=cv.solvePnP(np.ascontiguousarray(xyz,np.float64),
                        np.ascontiguousarray(image_points,np.float64),intrinsics,None,
                        flags=cv.SOLVEPNP_IPPE)
   except cv.error:
    continue
   if not ok or not np.isfinite(rv).all() or not np.isfinite(translation).all(): continue
   rotation=cv.Rodrigues(rv)[0]
   translation=translation.ravel()
   camera_center=-rotation.T@translation
   if ok and .65<camera_center[2]<2.65:
    poses.append((float(t),intrinsics@np.column_stack((rotation,translation)),camera_center,n))
   continue
  normalized_homography=np.linalg.solve(intrinsics,h)
  scale=2/(np.linalg.norm(normalized_homography[:,0])+np.linalg.norm(normalized_homography[:,1]))*np.sign(normalized_homography[2,2])
  a,b,translation=(normalized_homography*scale).T
  left_vectors,_,right_vectors=np.linalg.svd(np.column_stack((a,b,np.cross(a,b))))
  rotation=left_vectors@right_vectors
  camera_center=-rotation.T@translation
  if not .65<camera_center[2]<2.65:continue
  poses.append((float(t),intrinsics@np.column_stack((rotation,translation)),camera_center,n))
 return poses

def camera_at(poses,t):
 j=int(np.searchsorted([p[0] for p in poses],t))
 a,b=poses[max(0,j-1)],poses[min(j,len(poses)-1)]
 if min(abs(t-a[0]),abs(t-b[0]))>.51 and not (a[0]<t<b[0] and b[0]-a[0]<=1.51):return None
 w=np.clip((t-a[0])/(b[0]-a[0]),0,1) if b[0]>a[0] else 0
 return tuple((1-w)*a[k]+w*b[k] for k in (1,2))

def triangulate(views):
 rows=[]
 for p,xy in views:
  for axis in (0,1):
   row=xy[axis]*p[2]-p[axis]
   rows.append(row/np.linalg.norm(row[:3]))
 equation_matrix=np.array(rows)
 xyz=np.linalg.lstsq(equation_matrix[:,:3],-equation_matrix[:,3],rcond=None)[0]
 error=[]
 for p,xy in views:
  q=p@np.r_[xyz,1]
  if q[2]<=0:return xyz,float('inf')
  error.append(np.linalg.norm(q[:2]/q[2]-xy))
 return xyz,float(np.sqrt(np.mean(np.square(error))))

def refine_point(xyz, views, lenses):
 """refine the point in image space."""
 measured=[distort_pixels(xy,lens) if lens is not None else xy
           for (_,xy),lens in zip(views,lenses)]
 def residual(position):
  values=[]
  for (projection,_),xy,lens in zip(views,measured,lenses):
   q=projection[:,:3]@position+projection[:,3]
   if q[2]<=.05: return None
   pixel=q[:2]/q[2]
   if lens is not None: pixel=distort_pixels(pixel,lens)
   values.extend(pixel-xy)
  return np.asarray(values)
 current=residual(xyz)
 if current is None:
  return xyz,float('inf')
 for _ in range(6):
  derivatives=[residual(xyz+delta) for delta in np.eye(3)*.001]
  if any(value is None for value in derivatives): break
  jacobian=(np.asarray(derivatives)-current).T/.001
  step=np.linalg.lstsq(jacobian,-current,rcond=None)[0]
  if np.linalg.norm(step)<1e-5: break
  for fraction in (1,.5,.25,.125):
   trial=xyz+fraction*step
   error=residual(trial)
   if error is not None and error@error<current@current:
    xyz,current=trial,error
    break
  else:
   break
 return xyz,float(np.sqrt(current@current/len(views)))

def smooth_trajectory(rows):
 """smooth with a robust acceleration penalty."""
 if not rows:
  return []
 times=np.asarray([row[0] for row in rows])
 observations=np.asarray([row[1:4] for row in rows])
 residuals=np.asarray([row[4] for row in rows])
 estimates=observations.copy()
 # split at long occlusions
 splits=np.flatnonzero(np.diff(times)>1.01)+1
 for indices in np.split(np.arange(len(rows)),splits):
  if len(indices)<3:
   continue
  steps=np.diff(times[indices])/.25
  curvature=np.zeros((len(indices)-2,len(indices)))
  k=np.arange(len(indices)-2)
  left,right=steps[:-1],steps[1:]
  curvature[k,k]=2/(left*(left+right))
  curvature[k,k+1]=-2/(left*right)
  curvature[k,k+2]=2/(right*(left+right))
  penalty=3*curvature.T@curvature
  points=observations[indices]
  quality=1/(1+(residuals[indices]/6)**2)
  # downweight outliers
  weights=quality.copy()
  for _ in range(5):
   fit=np.linalg.solve(np.diag(weights)+penalty,weights[:,None]*points)
   distance=np.linalg.norm(fit-points,axis=1)
   weights=quality*np.minimum(1,.045/np.maximum(distance,1e-9))
  estimates[indices]=fit
 estimates[:,2]=np.maximum(estimates[:,2],0)
 return [[row[0],*xyz.round(4).tolist(),*row[4:]] for row,xyz in zip(rows,estimates)]

def planned():
 repo=analysis_dir.parents[1]
 sys.path.insert(0,str(repo))
 from mapping.mapping import load_map
 from path_planning.path_planner_xy import plan_path
 arena=load_map(str(repo/'maps/example_arena.png'))
 g,s,e=arena
 return np.asarray(plan_path(g,(s[1],len(g)-1-s[0]),(e[1],len(g)-1-e[0]),20))*.20

def write_csv(name,header,rows):
 with (analysis_dir/name).open('w',newline='') as out:
  writer=csv.writer(out)
  writer.writerow(header)
  writer.writerows(rows)

def build():
 from itertools import combinations
 lenses=[fit_lens(i) for i in range(3)]
 poses=[register(i,lens) for i,lens in enumerate(lenses)]
 tracks=[marked_tracks(i) for i in range(3)]
 supplemental=supplemental_landmarks(poses,lenses)
 # camera b uses the extra floor markers
 poses[1]=register(1,lenses[1],supplemental[1])
 flight=[]
 for t in np.arange(0,duration+.001,.25):
  views=[]
  for i in range(3):
   xy=observed(tracks[i],t+start[i])
   camera=camera_at(poses[i],t+start[i])
   if camera is not None and xy is not None:
    views.append((i,camera[0],undistort_pixels(xy,lenses[i])))
  candidates=[]
  for n in (3,2):
   for group in combinations(views,n):
    sample=[(p,xy) for _,p,xy in group]
    xyz,_=triangulate(sample)
    xyz,error=refine_point(xyz,sample,[lenses[i] for i,_,_ in group])
    if error<=11 and -.18<xyz[2]<2.5 and np.linalg.norm(xyz[:2])<9:
     candidates.append((error+4*(3-n),xyz,error,''.join('ABC'[i] for i,_,_ in group)))
  if candidates:
   _,xyz,error,used=min(candidates,key=lambda item:item[0])
   flight.append([round(float(t),3),*np.round(xyz,4).tolist(),round(error,2),used])
 raw_flight=flight
 flight=smooth_trajectory(raw_flight)
 path=planned()
 # align the plan to the first measured leg
 array=np.asarray([r[:4] for r in raw_flight])
 route=array[(array[:,0]>=7.25)&(array[:,0]<=15.75),1:3]
 if len(route)<4: raise RuntimeError('First travel leg could not be reconstructed')
 _,_,right_vectors=np.linalg.svd(route-route.mean(axis=0),full_matrices=False)
 bearing=right_vectors[0]*np.sign(right_vectors[0]@(route[-1]-route[0]))
 delta=path[1]-path[0]
 angle=math.atan2(bearing[1],bearing[0])-math.atan2(delta[1],delta[0])
 rotation=np.array([[math.cos(angle),-math.sin(angle)],[math.sin(angle),math.cos(angle)]])
 initial=floor_reference(2)
 camera=camera_at(poses[2],start[2])
 p=camera[0][:,[0,1,3]] if camera is not None else initial
 start_pixel=undistort_pixels([(345,253)],lenses[2])
 origin=warp(np.linalg.inv(p),start_pixel)[0]
 registered=(path-path[0])@rotation.T+origin
 # align the arena image to cell centres
 arena_corners=(np.array([[-.1,3.9],[4.9,3.9],[-.1,-.1]])-path[0])@rotation.T+origin
 cruise=array[(array[:,0]>=2)&(array[:,0]<=24),3]
 height=float(np.median(cruise))
 plan=np.c_[registered,np.full(len(path),height)].round(4)
 a,b=registered[:-1],registered[1:]
 d=b-a
 for row in flight:
  p=np.array(row[1:3])
  u=np.clip(np.sum((p-a)*d,axis=1)/np.sum(d*d,axis=1),0,1)
  row.append(round(float(np.min(np.linalg.norm(p-a-u[:,None]*d,axis=1))),4))
 camera_rows=[[round(t-start[i],3),'ABC'[i],*camera_center.round(4).tolist(),n]
              for i,seq in enumerate(poses) for t,p,camera_center,n in seq]
 header=['time_s','x_m','y_m','z_m','raw_reprojection_rms_px','views','horizontal_plan_distance_m']
 write_csv('trajectory.csv',header,flight)
 write_csv('planned.csv',['x_m','y_m','z_display_m'],plan)
 write_csv('camera_positions.csv',['time_s','camera','x_m','y_m','z_m','match_inliers'],camera_rows)
 pixel_rows=[]
 for i,segments in enumerate(tracks):
  for f in range(int(duration*30)+1):
   t=f/30
   xy=observed(segments,t+start[i])
   pixel_rows.append([round(t,4),'ABC'[i],round(t+start[i],4),*(np.round(xy,2) if xy is not None else ('',''))])
 write_csv('screen_tracks.csv',['time_s','camera','source_time_s','x_px','y_px'],pixel_rows)
 # floor tile layout
 tile_groups=[([(0,0),(1,-1),(0,-2),(-1,-1)],np.zeros(2)),
              ([(5,0),(6,-1),(5,-2),(4,-1)],supplemental[0][0][0]-supplemental_marks[0][0][0]*side),
              ([(-5,0),(-4,-1),(-5,-2),(-6,-1)],supplemental[1][0][0]-supplemental_marks[1][0][0]*side)]
 tiles=[[[x*side+offset[0],y*side+offset[1],0]
         for x,y in [(a,b),(a+1,b),(a+1,b+1),(a,b+1)]]
        for corners,offset in tile_groups for a,b in corners]
 floor_guides=[]
 for i,sequence in enumerate(poses):
  samples=[]
  for t,projection,_,_ in sequence:
   points=np.asarray(tiles)
   projected=points@projection[:,:3].T+projection[:,3]
   depth=projected[:,:,2]
   polygons=[]
   for raw,z in zip(projected,depth):
    pixels=None
    if np.all(z>.05):
     pixels=raw[:,:2]/z[:,None]
     if lenses[i] is not None: pixels=distort_pixels(pixels,lenses[i])
     pixels=pixels.round(2).tolist()
    polygons.append(pixels)
   samples.append([round(t-start[i],3),polygons,projection.round(6).tolist()])
  floor_guides.append(samples)
 payload={'flight':flight,'arenaCorners':np.c_[arena_corners,np.zeros(3)].round(5).tolist(),'tiles':tiles,'floorGuides':floor_guides,'plan':plan.tolist(),'cameraRows':camera_rows,
           'duration':duration,'offsets':start,'height':round(height,3),
           'files':[p.name for p in video_files],
           'lenses':[None if lens is None else [float(lens[0][0,0]),float(lens[1][0,0])] for lens in lenses],
           'tracks':[[s.tolist() for s in group] for group in tracks]}
 from tile_alignment import align_tiles
 align_tiles(payload)
 (analysis_dir/'flight-data.js').write_text('window.flightData = '+json.dumps(payload)+';\n',encoding='utf-8')

if __name__=='__main__':
 build()
