"""export the synchronized replay."""
import json
import math

from reconstruct import analysis_dir, video_files, getframe, observed, marked_tracks, cv, np

width, height = 1280, 760
fps = 30
cyan = (250, 228, 93)
gold = (117, 202, 255)
purple = (250, 191, 193)
ink = (244, 237, 226)
muted = (205, 187, 158)


def text(frame, value, xy, size=.52, color=ink):
    cv.putText(frame, str(value), xy, cv.FONT_HERSHEY_SIMPLEX, size, color, 1, cv.LINE_AA)


def main():
    payload = json.loads((analysis_dir / 'flight-data.js').read_text(encoding='utf-8')
                         .removeprefix('window.flightData = ').strip().removesuffix(';'))
    flight = payload['flight']
    sample_times = np.array([row[0] for row in flight])
    route = payload['plan']
    positions = [np.array([[r[0], *r[2:5]] for r in payload['cameraRows'] if r[1] == name])
                 for name in 'ABC']
    tracks = [marked_tracks(i) for i in range(3)]
    sources = [cv.VideoCapture(str(file)) for file in video_files]
    offsets = payload['offsets']
    for capture, offset in zip(sources, offsets):
        capture.set(cv.CAP_PROP_POS_FRAMES, round(offset * fps))
    destination = analysis_dir / 'synchronized-flight.webm'
    temporary = analysis_dir / 'synchronized-flight.rendering.webm'
    output = cv.VideoWriter(str(temporary), cv.VideoWriter_fourcc(*'VP80'), fps, (width, height))
    if not output.isOpened():
        raise RuntimeError('OpenCV could not start the VP8 writer')
    xmin, xmax, ymin, ymax = -4, 4, -4, 5
    xy_center = np.array([(xmin+xmax)/2, (ymin+ymax)/2])
    angle, tilt, scale = -.62, .6, 67
    c, s = math.cos(angle), math.sin(angle)

    def project(point):
        x, y = np.asarray(point[:2]) - xy_center
        z = point[2]
        return (round(438 + scale * (c*x-s*y)),
                round(410 + scale * ((s*x+c*y)*math.sin(tilt)-z*math.cos(tilt))))

    def line(frame, start, stop, color, weight=1):
        cv.line(frame, project(start), project(stop), color, weight, cv.LINE_AA)

    template = np.full((height, width, 3), (24,16,11), np.uint8)
    cv.rectangle(template, (15,54), (864,707), (35,23,14), -1)
    text(template, 'Tello flight reconstruction', (21,37), .94)
    text(template, 'Smoothed flight', (25,739), .55, cyan)
    text(template, 'Planned route', (245,739), .55, gold)
    text(template, 'Camera estimates', (405,739), .55, purple)
    for x in range(xmin,xmax+1):
        line(template, (x,ymin,0), (x,ymax,0), (73,56,38))
        text(template, x, project((x,ymax,0)), .38, muted)
    for y in range(ymin,ymax+1):
        line(template, (xmin,y,0), (xmax,y,0), (73,56,38))
        text(template, y, project((xmax,y,0)), .38, muted)
    line(template, (xmin,ymin,0), (xmin,ymin,2), muted)
    text(template, 'Z', project((xmin,ymin,2)), .45, muted)
    text(template, 'X / m', project((xmax,ymax+.4,0)), .43, muted)
    text(template, 'Y / m', project((xmax+.4,ymax,0)), .43, muted)
    for a,b in zip(route,route[1:]):
        a,b=np.array(a),np.array(b)
        for u in np.arange(0,1,.12):
            line(template, a+(b-a)*u, a+(b-a)*min(1,u+.073), gold, 2)
    for point,label in ((route[0],'Start'),(route[-1],'Goal')):
        xy=project(point)
        cv.circle(template,xy,4,gold,-1,cv.LINE_AA)
        text(template,label,(xy[0]+8,xy[1]-7),.43,gold)
    for a,b in zip(flight,flight[1:]):
        if b[0]-a[0]<=.26:
            line(template,a[1:4],b[1:4],(144,127,60),2)

    for index in range(round(payload['duration']*fps)+1):
        t = index / fps
        frame = template.copy()
        text(frame,f'{t:05.2f} s',(749,37),.73)
        for a,b in zip(flight,flight[1:]):
            if b[0]>t:
                break
            if b[0]-a[0]<=.26:
                line(frame,a[1:4],b[1:4],cyan,2)
        right = int(np.searchsorted(sample_times, t))
        xyz = None
        if right < len(flight) and abs(sample_times[right]-t) < 1e-7:
            xyz = flight[right][1:4]
        elif 0 < right < len(flight) and sample_times[right]-sample_times[right-1] <= .26:
            a, b = flight[right-1], flight[right]
            alpha = (t-a[0])/(b[0]-a[0])
            xyz = (1-alpha)*np.asarray(a[1:4])+alpha*np.asarray(b[1:4])
        if xyz is not None:
            line(frame,[*xyz[:2],0],xyz,(144,127,60))
            cv.circle(frame,project(xyz),6,cyan,-1,cv.LINE_AA)
            text(frame,'XYZ  '+', '.join(f'{v:.2f}' for v in xyz)+' m',(25,686),.59)
        else:
            text(frame,'No triangulated position',(25,686),.59,muted)
        for i,(capture,rows,segments) in enumerate(zip(sources,positions,tracks)):
            top=33+i*241
            source=getframe(capture,i)
            text(frame,f'Camera {"ABC"[i]}',(886,top-9),.56)
            if source is None:
                cv.rectangle(frame,(885,top),(1268,top+215),(18,13,9),-1)
                text(frame,'Recording ended',(984,top+105),.60,muted)
            else:
                source_t=t+offsets[i]
                center=observed(segments,source_t)
                if center is not None:
                    side=14 if i==2 and source_t<27 else 11
                    a=tuple(np.rint(center-side).astype(int))
                    b=tuple(np.rint(center+side).astype(int))
                    cv.rectangle(source,a,b,(20,15,8),4,cv.LINE_AA)
                    cv.rectangle(source,a,b,cyan,2,cv.LINE_AA)
                frame[top:top+216,885:1269]=cv.resize(source,(384,216),interpolation=cv.INTER_AREA)
            nearest_pose=int(np.argmin(abs(rows[:,0]-t)))
            if abs(rows[nearest_pose,0]-t)<=.51:
                xyz=rows[nearest_pose,1:4]
                xy=project(xyz)
                line(frame,[*xyz[:2],0],xyz,(144,111,110))
                cv.circle(frame,xy,4,purple,-1,cv.LINE_AA)
                text(frame,f'Camera {"ABC"[i]}',(xy[0]+8,xy[1]-6),.45,purple)
        output.write(frame)
        if index==360:
            cv.imwrite(str(analysis_dir/'replay-preview.png'),frame)
    output.release()
    for capture in sources:
        capture.release()
    temporary.replace(destination)
    print(destination)


if __name__ == '__main__':
    main()
