"""align floor overlays in the replay."""

import cv2 as cv
import numpy as np

side = .507
b_reference = [
    (10, [(359,159),(393,169),(376,177),(337,166),(381,153),(414,161),(436,180),(418,189)]),
    (35, [(50,134.7),(92,140),(67,150),(26,146),(71,126),(107,130),(127,144),(111,155)]),
    (40, [(28,121),(69,124),(46,137),(2,133),(47,111),(86,113),(108,128),(91,140)]),
]
b_lattice = np.array([(-5,-1),(-5,0),(-4,0),(-4,-1),(-6,-1),(-6,0),(-5,1),(-4,1)])*side


a_lattice = np.asarray([(0,0),(1,0),(1,-1),(0,-1),(1,1),(0,1),(1,-2),(0,-2),
                        (2,-1),(2,0),(-1,-1),(-1,0)])*side
# pan keyframes for camera a
a_pan = [
    (29, [(250,223),(220,214),(238.5,202),(266.5,209.5),(197,228),(227,240),(253,194),(279,199),(214,197),(196,206),(298,219),(285,233)]),
    (30, [(250,222.5),(220.5,213),(239.5,202),(267,209),(198,227),(228,239),(253,194),(279,199),(214,197),(197,205),(298,218),(286,232)]),
    (31, [(255,214.5),(226,205),(244,194),(271,202),(204,218),(233,230),(259,187),(284,192),(220,189),(204,196),(302,211),(289,225)]),
    (32, [(266,214.5),(238.5,204.5),(257,194.5),(285,203),(216,216),(242,228),(274,188),(298,194),(233,189),(217,195),(315,212),(298,227)]),
    (33, [(274.5,213),(248.5,204),(268,194.5),(293,202),(226,215),(248,226),(286,187),(309,193),(246,189),(230,195),(323,211),(308,223)]),
    (34, [(276,196),(253,188),(272.5,180),(296,186.5),(231,198),(253,208),(288,174),(311,178),(251,176),(236,182),(322,194),(305,205)]),
    (35, [(277.5,190),(256.5,182),(276.5,175),(299,181),(235,191),(256,200),(293,169),(315,174),(260,170),(241,175),(323,189),(305,199)]),
    (35.2, [(277.5,187),(257,179),(277.5,172),(300,179),(235,187),(257,195),(295,166),(315,171),(261,167),(241,172),(323,187),(302,196)]),
]


def replace_a_pan(data):
    focal,_ = data["lenses"][0]
    intrinsics=np.array([[focal,0,240],[0,focal,135],[0,0,1.]])
    xyz=np.c_[a_lattice,np.zeros(len(a_lattice))]
    keyframes=[]
    for time,points in a_pan:
        ok,rv,translation=cv.solvePnP(xyz,np.array(points,dtype=float),intrinsics,None,flags=cv.SOLVEPNP_IPPE)
        if not ok:
            raise ValueError(f"Cannot fit Camera A at {time}")
        keyframes.append([time,*rv.ravel(),*translation.ravel()])
    keyframes=np.asarray(keyframes)
    first=a_pan[0][0]-data["offsets"][0]
    earlier=[row for row in data["floorGuides"][0] if row[0]<first-.001]
    for source in np.r_[np.arange(29,35.2,.1),35.25]:
        rv,translation=np.array([np.interp(source,keyframes[:,0],keyframes[:,col])
                        for col in range(1,7)]).reshape(2,3)
        matrix=intrinsics@np.column_stack((cv.Rodrigues(rv)[0],translation))
        earlier.append([round(source-data["offsets"][0],3),[None]*12,matrix.round(6).tolist()])
    data["floorGuides"][0]=earlier

def reference(data, camera, time):
    return np.asarray(min(data["floorGuides"][camera],
                          key=lambda row: abs(row[0]+data["offsets"][camera]-time))[2])


def project(matrix, xyz, lens):
    q = np.asarray(xyz) @ matrix[:,:3].T + matrix[:,3]
    pixels = q[...,:2]/q[...,2,None]
    if lens:
        focal,k = lens
        delta = pixels-[240,135]
        radius_squared = np.minimum(2.5,np.sum(delta**2,axis=-1,keepdims=True)/focal**2)
        pixels = [240,135]+delta*(1+k*radius_squared)
    return pixels


# corners of tiles 9–12
a_edge = [
    (15, [(1,1,377,251),(1,0,429,264),(2,1,426,245)]),
    (25, [(1,1,379,246),(1,0,431,257),(1,2,377,265),(2,1,428,239)]),
    (29, [(1,1,383,241),(1,0,438,253),(1,2,380,262),(2,1,432,234)]),
    (31, [(1,1,386,235),(1,0,442,249),(1,2,382,254),(2,1,436,230)]),
    (33, [(1,1,410,238),(1,0,472,256),(1,2,400,257)]),
    (34, [(1,1,400,217),(1,0,457,233),(1,2,385,234),(1,3,447,254)]),
    (34.5, [(1,1,402,215),(1,0,455,231),(1,2,387,230),(1,3,446,250)]),
    (35, [(1,1,397,214),(1,0,453,230),(1,2,381,228),(1,3,440,250)]),
    (35.2, [(1,1,397,212),(1,0,451,228),(1,2,379,226),(1,3,438,247)]),
]
b_edge_order = [(3,0),(3,1),(3,2),(3,3),(0,1),(0,2),(0,3),(1,2)]
b_edge = [
    (35, [(70,126),(50,135),(89,140),(106,129),(67,151),(111,155),None,(41,165)]),
    (36, [(63,122),(42,131),(80,135),(98,125),(58,147),(103,151),(119,140),(30,162)]),
    (37, [(45,117),(25,126),(65,130),(83,120),(43,142),(86,146),(104,134),(15,156)]),
    (38, [(37,112),(16,121),(55,126),(74,115),(34,138),(78,142),(96,130),None]),
    (39, [(43,110),(20,120),(59,123),(78,113),(38,136),(82,140),(100,128),None]),
    (40, [(48,112),(30,121),(69,124),(86,113),(46,137),(91,140),(108,128),(18,153)]),
    (40.5, [(54,112),(34,121),(73,124),(90,113),(50,137),(95,142),(112,128),(22,154)]),
    (40.95, [(57,111),(37,121),(75,124),(93,113),(55,137),(99,142),(115,127),(26,154)]),
]


def edge_adjustments(data, tiles, camera):
    if camera==0:
        marks=a_edge
    else:
        marks=[(t,[(i,j,*point) for (i,j),point in zip(b_edge_order,coords) if point])
               for t,coords in b_edge]
    estimates=[]
    for t,rows in marks:
        predicted=np.array([project(reference(data,camera,t),tiles[8+i,j],
                                    data["lenses"][camera]) for i,j,_,_ in rows])
        observed=np.array([(x,y) for _,_,x,y in rows])
        centre=predicted.mean(axis=0)
        centered=(predicted-centre)/50
        # fit a local affine correction
        basis=np.c_[centered,np.ones(len(centered))]
        ridge=np.diag([.22,.22,0])
        adjustment=np.linalg.lstsq(np.vstack((basis,ridge)),
                                   np.vstack((observed-predicted,np.zeros((3,2)))),rcond=None)[0]
        adjustment[:2]/=50
        adjustment[2]-=centre@adjustment[:2]
        estimates.append([t,*adjustment.ravel()])
    if camera==1:
        estimates.insert(0,[34.5,*([0]*6)])
    return np.array(estimates)


def align_tiles(data):
    tiles = np.asarray(data["tiles"], dtype=float)
    current = tiles[8,0,:2]-[-5*side,0]
    observations = [(reference(data,1,t),np.asarray(points)) for t,points in b_reference]

    def residual(offset):
        xyz = np.c_[b_lattice+offset,np.zeros(len(b_lattice))]
        return np.vstack([project(matrix,xyz,data["lenses"][1])-points
                          for matrix,points in observations]).ravel()

    offset = current.copy()
    for _ in range(5):
        error = residual(offset)
        jacobian = np.column_stack([(residual(offset+delta)-error)/.001 for delta in np.eye(2)*.001])
        # regularize the tile offset
        w = np.sqrt(np.minimum(1,3/np.maximum(abs(error),1e-9)))
        offset -= np.linalg.lstsq(np.vstack((jacobian*w[:,None],np.eye(2)/.12)),
                                  np.r_[error*w,offset/.12],rcond=None)[0]
    tiles[8:,:,:2] += np.array([-5*side,0])+offset-tiles[8,0,:2]
    replace_a_pan(data)

    # anchor the overlay to camera c corners
    matrix = reference(data,2,12)
    focal,k = data["lenses"][2]
    intrinsic = np.array([[focal,0,240],[0,focal,135],[0,0,1.]])
    marked = np.array([(42.5,217.5),(7.5,268.5),(79.5,253.)])
    undistorted = cv.undistortPoints(marked[:,None,:],intrinsic,np.array([k,0,0,0,0]),P=intrinsic)[:,0,:]
    q = np.c_[undistorted,np.ones(3)] @ np.linalg.inv(matrix[:,[0,1,3]]).T
    corrected_floor = q[:,:2]/q[:,2,None]
    anchor = tiles[[8,8,9],[2,1,2],:2]
    C_warp = np.linalg.solve(np.c_[anchor,np.ones(3)],corrected_floor)

    for i,guide in enumerate(data["floorGuides"]):
        xyz = tiles.copy()
        if i==2:
            xyz[8:,:,:2] = np.c_[xyz[8:,:,:2].reshape(-1,2),np.ones(16)].dot(C_warp).reshape(4,4,2)
        corrections=edge_adjustments(data,tiles,i) if i<2 else None
        for row in guide:
            projection = np.asarray(row[2])
            depth = xyz @ projection[2,:3]+projection[2,3]
            row[1] = [
                project(projection,quad,data["lenses"][i]) if np.all(z>.05) else None
                for quad,z in zip(xyz,depth)
            ]
            source=row[0]+data["offsets"][i]
            adjustment=None
            if corrections is not None and (i==0 or source>=34.5):
                adjustment=np.array([np.interp(source,corrections[:,0],corrections[:,k])
                                     for k in range(1,7)]).reshape(3,2)
            for j,quad in enumerate(row[1]):
                if quad is None:
                    continue
                if j>=8 and adjustment is not None:
                    quad=quad+np.c_[quad,np.ones(4)]@adjustment
                row[1][j]=quad.round(2).tolist()
    data["tiles"] = tiles.tolist()
