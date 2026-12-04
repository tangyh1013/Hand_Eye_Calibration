"""Local-process preview push into a bounded latest-frame cache; no image files."""
import copy
import hashlib
import json
import os
import socket
import struct
import threading
from pathlib import Path

MAX_MESSAGE=8*1024*1024
TOPICS={'frame','scene','motion','video','start_checks'}


def address(destination):
    # Linux abstract Unix sockets have no filesystem entry or path-length issue.
    return '\0eno-calibration-'+hashlib.sha256(str(Path(destination).resolve()).encode()).hexdigest()[:32]


def _read(sock,count):
    parts=[]
    while count:
        part=sock.recv(count)
        if not part:raise EOFError('Incomplete preview message')
        parts.append(part);count-=len(part)
    return b''.join(parts)


def push(destination,topic,metadata,images=None):
    images=images or {}
    if topic not in TOPICS:raise ValueError('Unknown preview topic')
    header=json.dumps(dict(topic=topic,metadata=metadata,images={n:len(v) for n,v in images.items()}),allow_nan=False).encode()
    body=struct.pack('!I',len(header))+header+b''.join(images.values())
    if len(body)>MAX_MESSAGE:raise ValueError('Preview message too large')
    try:
        with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as client:
            client.settimeout(.2);client.connect(address(destination))
            client.sendall(struct.pack('!I',len(body))+body)
            return client.recv(1)==b'\x01'
    except (OSError,EOFError):
        # Preview is optional for offline collection and must not block motion.
        return False


class LivePreview:
    def __init__(self,destination,names):
        self.destination=destination;self.names=set(names)
        self.condition=threading.Condition();self.frames={};self.states={};self.version=0
        self.closed=False;self.listener=None;self.thread=None

    def start(self):
        if self.thread is not None or self.closed:raise RuntimeError('Preview receiver already started/closed')
        listener=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)
        try:
            listener.bind(address(self.destination));listener.listen(4);listener.settimeout(.2)
        except BaseException:listener.close();raise
        self.listener=listener
        self.thread=threading.Thread(target=self._receive,name='calibration-preview',daemon=True);self.thread.start()

    def update(self,topic,metadata,images=None):
        images=images or {}
        if topic not in TOPICS or not isinstance(metadata,dict) or not set(images)<=self.names:
            raise ValueError('Invalid preview channel')
        with self.condition:
            if self.closed:return
            self.version+=1;self.states[topic]=copy.deepcopy(metadata)
            for name,jpeg in images.items():self.frames[name]=(self.version,bytes(jpeg))
            self.condition.notify_all()

    def _receive(self):
        while not self.closed:
            try:connection,_=self.listener.accept()
            except socket.timeout:continue
            except OSError:break
            with connection:
                try:
                    connection.settimeout(.2)
                    _,uid,_=struct.unpack('3i',connection.getsockopt(socket.SOL_SOCKET,socket.SO_PEERCRED,12))
                    if uid!=os.getuid():continue
                    size=struct.unpack('!I',_read(connection,4))[0]
                    if not 4<=size<=MAX_MESSAGE:continue
                    body=_read(connection,size);n=struct.unpack('!I',body[:4])[0]
                    if n>min(size-4,256*1024):continue
                    header=json.loads(body[4:4+n]);offset=4+n;images={}
                    for name,length in header['images'].items():
                        if not isinstance(length,int) or length<0 or offset+length>size:raise ValueError('Invalid JPEG length')
                        images[name]=body[offset:offset+length];offset+=length
                    if offset!=size:raise ValueError('Invalid preview payload')
                    self.update(header['topic'],header['metadata'],images)
                    connection.sendall(b'\x01')
                except (OSError,EOFError,ValueError,KeyError,TypeError,AttributeError,struct.error):
                    continue

    def metadata(self,topic):
        with self.condition:return copy.deepcopy(self.states.get(topic,{}))

    def frame(self):return self.metadata('frame')

    def image(self,name):
        with self.condition:return self.frames.get(name)

    def wait_image(self,name,previous,timeout=.5):
        with self.condition:
            self.condition.wait_for(lambda:self.closed or (name in self.frames and self.frames[name][0]!=previous),timeout)
            frame=self.frames.get(name)
            return frame if frame is not None and frame[0]!=previous else None

    def clear(self):
        with self.condition:self.frames.clear();self.states.clear();self.condition.notify_all()

    def close(self):
        with self.condition:self.closed=True;self.condition.notify_all()
        if self.listener is not None:self.listener.close()
        if self.thread is not None:
            self.thread.join(timeout=1.)
            if self.thread.is_alive():raise RuntimeError('Preview receiver did not stop')
