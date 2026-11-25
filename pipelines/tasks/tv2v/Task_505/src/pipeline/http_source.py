"""Bounded range reads of official ZIP members; never fetch a full video archive."""
import io
from urllib.request import Request,urlopen

class RemoteZip(io.RawIOBase):
    def __init__(self,url):
        self.url=url;self.pos=0;self.cache={};self.transferred=0
        with urlopen(Request(url,method="HEAD"),timeout=30) as r:self.size=int(r.headers["Content-Length"])
    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        self.pos=offset if whence==0 else self.pos+offset if whence==1 else self.size+offset
        if self.pos<0:raise ValueError("negative seek")
        return self.pos
    def read(self,n=-1):
        end=min(self.size,self.pos+(n if n>=0 else self.size-self.pos));out=[]
        while self.pos<end:
            block=self.pos//1048576;start=block*1048576;stop=min(self.size,start+1048576)-1
            if block not in self.cache:
                with urlopen(Request(self.url,headers={"Range":f"bytes={start}-{stop}"}),timeout=90) as r:
                    if r.status!=206 or r.headers["Content-Range"]!=f"bytes {start}-{stop}/{self.size}":
                        raise ValueError("server ignored exact bounded Range")
                    blob=r.read(stop-start+2)
                    if len(blob)!=stop-start+1:raise ValueError("range-length")
                self.transferred+=len(blob)
                if self.transferred>128*1048576:raise ValueError("bounded preview transfer limit")
                self.cache[block]=blob
            take=min(end-self.pos,stop+1-self.pos)
            out.append(self.cache[block][self.pos-start:self.pos-start+take]);self.pos+=take
        return b"".join(out)
