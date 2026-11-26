"""Build a standalone, content-verified task checkout from a delivery package."""
from pathlib import Path,PurePosixPath
import argparse,hashlib,json,os,re,subprocess
import urllib.parse
from urllib.parse import quote,unquote,urlsplit,urlunsplit

GITHUB_BLOB = 'https://github.com/hokindeng/omni-reason/blob/main/'
GITHUB_RAW = 'https://raw.githubusercontent.com/hokindeng/omni-reason/main/'

def _escaped(text,index):
    backslashes=0
    while index>0 and text[index-1]=='\\':
        backslashes+=1;index-=1
    return bool(backslashes%2)

def _code_mask(text):
    """Protect fenced/indented code and backtick spans from link rewriting."""
    mask=bytearray(len(text));offset=0;fence=None
    for line in text.splitlines(keepends=True):
        marker=re.match(r'^ {0,3}(`{3,}|~{3,})',line)
        if fence:
            mask[offset:offset+len(line)]=b'\1'*len(line)
            if marker and marker[1][0]==fence[0] and len(marker[1])>=len(fence) and not line[marker.end():].strip():fence=None
        elif marker:
            fence=marker[1];mask[offset:offset+len(line)]=b'\1'*len(line)
        elif line.startswith(('    ','\t')):
            mask[offset:offset+len(line)]=b'\1'*len(line)
        offset+=len(line)
    for match in re.finditer(r'`+',text):
        if mask[match.start()] or _escaped(text,match.start()):continue
        end=re.search(r'(?<!`)'+re.escape(match[0])+r'(?!`)',text[match.end():])
        if end:
            stop=match.end()+end.end()
            if not any(mask[match.start():stop]):mask[match.start():stop]=b'\1'*(stop-match.start())
    return mask

def _destination(text,start):
    """Return the URL slice, excluding optional angle brackets and link title."""
    while start<len(text) and text[start].isspace():start+=1
    if start==len(text):return None
    if text[start]=='<':
        end=start+1
        while end<len(text):
            if text[end]=='>' and not _escaped(text,end):return start+1,end,end+1
            if text[end]=='\n':return None
            end+=1
        return None
    end=start;depth=0
    while end<len(text):
        char=text[end]
        if _escaped(text,end):end+=1;continue
        if char.isspace():break
        if char=='(':depth+=1
        if char==')':
            if depth==0:break
            depth-=1
        end+=1
    return (start,end,end) if end>start and depth==0 else None

def rebase_markdown_links(raw,package,source,task_directory):
    """Keep local task links; point package-wide docs/assets to the public repo.

    Resolve links at their original package location before moving the task.
    Escaping that package is an error, including through a percent-encoded path
    or a symlink. Code examples, external URLs and anchors are left untouched.
    """
    text=raw.decode('utf-8');package=Path(package).resolve()
    source=Path(source).resolve();task_directory=Path(task_directory).resolve()
    if not source.is_relative_to(task_directory) or not task_directory.is_relative_to(package):raise ValueError('Unsafe Markdown source directory')
    mask=_code_mask(text);changes={};count=0
    def reference_key(value):return ' '.join(value.split()).casefold()
    image_references=set()
    for match in re.finditer(r'!\[([^\]\n]*)\](?:\[([^\]\n]*)\])?',text):
        if mask[match.start()] or _escaped(text,match.start()):continue
        if text[match.end():match.end()+1]=='(':continue
        image_references.add(reference_key(match[2] or match[1]))
    def replace(start,end,image):
        nonlocal count
        if any(mask[start:end]):return
        original=text[start:end]
        value=re.sub(r'\\([!"#$%&\'()*+,\-./:;<=>?@\[\]\\^_`{|}~])',r'\1',original)
        parts=urlsplit(value)
        if parts.scheme or parts.netloc or not parts.path:return
        path=unquote(parts.path)
        if '\x00' in path or '\\' in path:raise ValueError('Unsafe Markdown link: '+original)
        target=(source.parent/path).resolve()
        if not target.is_relative_to(package):raise ValueError('Markdown link escapes package: '+original)
        if target.is_relative_to(task_directory):return
        base=GITHUB_RAW if image else GITHUB_BLOB
        url=base+quote(target.relative_to(package).as_posix(),safe='/')
        public=urlsplit(url)
        changes[(start,end)]=urlunsplit((public.scheme,public.netloc,public.path,parts.query,parts.fragment));count+=1
    # Definitions also serve collapsed and shortcut reference links.
    for match in re.finditer(r'^ {0,3}\[([^\]\n]+)\]:[ \t]*',text,re.MULTILINE):
        if mask[match.start()] or _escaped(text,match.start()):continue
        destination=_destination(text,match.end())
        if destination:replace(*destination[:2],reference_key(match[1]) in image_references)
    index=0
    while index<len(text):
        if text[index]!='[' or mask[index] or _escaped(text,index):index+=1;continue
        image=index>0 and text[index-1]=='!' and not _escaped(text,index-1)
        close=index+1;depth=1
        while close<len(text) and depth:
            if not _escaped(text,close):
                if text[close]=='[':depth+=1
                if text[close]==']':depth-=1
            close+=1
        if depth or text[close:close+1]!='(':index+=1;continue
        destination=_destination(text,close+1)
        if destination:
            start,end,after=destination
            suffix=text[after:]
            # A destination may be followed by a quoted/parenthesized title.
            finish=re.match(r'\s*(?:(?:"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|\((?:\\.|[^)\\])*\))\s*)?\)',suffix)
            if finish:replace(start,end,image);index=after+finish.end();continue
        index=close
    for (start,end),value in sorted(changes.items(),reverse=True):text=text[:start]+value+text[end:]
    return text.encode('utf-8'),count

TOKEN=re.compile(r'__OMNI_[A-Z0-9_]+__')

def validate_value(value,kind):
    if not isinstance(value,str) or not value or any(c in value for c in "\n\r\t'\"\\`$") or TOKEN.search(value):
        raise ValueError('Setting must be nonempty text without quoting, shell or template syntax')
    if not re.fullmatch(r'[A-Za-z0-9_./:@+,=-]+',value):
        raise ValueError('Setting contains characters unsafe in source templates')
    if kind=='bucket' and not re.fullmatch(r'[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]',value):
        raise ValueError('Invalid S3 bucket name')
    if kind=='path' and not (value.startswith('/') or re.match(r'^[A-Za-z]:/',value)):
        raise ValueError('Workspace path must be absolute')
    if kind=='url':
        p=urllib.parse.urlsplit(value)
        if p.scheme not in {'http','https'} or not p.hostname or p.username or p.password or p.query or p.fragment:
            raise ValueError('Expected HTTP(S) base URL without embedded credentials/query/fragment')
    if kind=='account' and not re.fullmatch(r'\d{12}',value):raise ValueError('Invalid AWS account ID')
    if kind=='resource' and not re.fullmatch(r'[A-Za-z0-9._:/+=,@-]+',value):raise ValueError('Invalid infrastructure identifier')
    if kind=='s3_uri':
        p=urllib.parse.urlsplit(value)
        if p.scheme!='s3' or not p.netloc or not p.path or p.query or p.fragment:raise ValueError('Invalid S3 location')
    return value


def sha(raw):return hashlib.sha256(raw).hexdigest()

def prepare(package,task,settings,output):
    package=Path(package).resolve();output=Path(output).absolute()
    if output.exists():raise ValueError('Output must be a new directory')
    if not re.fullmatch(r'(tv2v|rv2v):(?:Task_[A-Za-z0-9_-]+|S-\d+)',task):raise ValueError('Invalid task key')
    catalog=json.loads((package/'pipelines/tasks/registry.json').read_text())['rows']
    choices=[c for c in catalog if c['task_key']==task]
    if len(choices)!=1:raise ValueError('Task must have exactly one implementation in the registry')
    c=choices[0]
    task_directory=(package/c['directory']).resolve()
    if not task_directory.is_relative_to(package):raise ValueError('Unsafe task package directory')
    schema=json.loads((package/'pipelines/tasks/configuration/schema.json').read_text())['settings']
    rows=[json.loads(line) for line in (package/'tools/release/metadata/delivery-files.jsonl').read_text().splitlines()]
    prefix=c['directory']+'/'
    # Task code finds the checkout root two folders above the task (TASK_ROOT.parents[2]).
    nest=f"pipelines/{task.split(':')[0]}/{c['directory'].rsplit('/',1)[1]}/"
    selected=[r for r in rows if r['path'].startswith(prefix)]
    if not selected:raise ValueError('Missing task files')
    prepared={};source_records=[];needed=set()
    for r in selected:
        rel=PurePosixPath(r['path']);source=package.joinpath(*rel.parts)
        if rel.is_absolute() or '..' in rel.parts or source.is_symlink() or not source.resolve().is_relative_to(package):raise ValueError('Unsafe source path')
        if not source.is_file():raise ValueError('Missing source resource: '+r['path']+'. Restore it with python3 tools/restore_source_resources.py; see docs/source-resources.md.')
        raw=source.read_bytes()
        if sha(raw)!=r['sha256']:raise ValueError('Source checksum mismatch: '+r['path'])
        tokens=set(re.findall(rb'__OMNI_[A-Z0-9_]+__',raw))
        for token in tokens:
            key=token.decode();needed.add(key)
            if key not in settings or key not in schema:raise ValueError('Missing/unknown setting: '+key)
            validate_value(settings[key],schema[key]['type'])
        body=raw
        for token in tokens:body=body.replace(token,settings[token.decode()].encode())
        links_rebased=0
        if source.suffix.lower() in {'.md','.markdown'}:body,links_rebased=rebase_markdown_links(body,package,source,task_directory)
        suffix=r['path'][len(prefix):];target=PurePosixPath(suffix)
        prepared[nest+target.as_posix()]=(body,source.stat().st_mode&0o111)
        source_records.append({'package_path':r['path'],'workspace_path':nest+target.as_posix(),'template_sha256':r['sha256'],'configured_sha256':sha(body),'documentation_links_rebased':links_rebased})
        # Selected, verified shared contracts remain independently addressable.
        for marker,dest in [('_release_vendor/canonical-reference/','reference/'),('_release_vendor/root-audit/','audit/')]:
            if suffix.startswith(marker):prepared[dest+suffix[len(marker):]]=(body,source.stat().st_mode&0o111)
    provenance={'schema_version':1,'task_key':task,'upstream_commit':c['commit'],'upstream_source_root':c['source_root'],'source_package_directory':c['directory'],'identity_policy':'This checkout is a new release export. Its Git HEAD identifies the delivered and configured files, not the historical producing commit.','historical_reproduction':False,'source_files':source_records,'setting_names':sorted(needed),'settings_sha256':sha(json.dumps({k:settings[k] for k in sorted(needed)},sort_keys=True).encode())}
    prepared['SOURCE.json']=((json.dumps(provenance,indent=2,sort_keys=True)+'\n').encode(),0)
    # Running task code writes bytecode; clean-worktree checks must not count it.
    prepared['.gitignore']=(b'__pycache__/\n*.py[cod]\n',0)
    if nest+'README.md' not in prepared:raise ValueError('Selected task is missing its README.md')
    output.mkdir(parents=True)
    for rel,(body,executable) in prepared.items():
        target=output/rel;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(body)
        target.chmod(0o755 if executable else 0o644)
    env={k:v for k,v in os.environ.items() if not k.startswith('GIT_')}
    env.update({'GIT_CONFIG_NOSYSTEM':'1','GIT_CONFIG_GLOBAL':'/dev/null','GIT_AUTHOR_NAME':'Release Export','GIT_AUTHOR_EMAIL':'release-export@localhost','GIT_COMMITTER_NAME':'Release Export','GIT_COMMITTER_EMAIL':'release-export@localhost','GIT_AUTHOR_DATE':'2026-10-28T00:00:00+0000','GIT_COMMITTER_DATE':'2026-10-28T00:00:00+0000'})
    def git(*args,input=None):return subprocess.check_output(['git','-C',str(output),'-c','core.hooksPath=/dev/null','-c','core.autocrlf=false',*args],input=input,env=env)
    git('init','-q','--template=')
    git('config','core.filemode','false')
    git('add','--pathspec-from-file=-','--pathspec-file-nul',input=b''.join(rel.encode()+b'\0' for rel in sorted(prepared)))
    tree=git('write-tree').decode().strip();commit=git('commit-tree',tree,input=b'Standalone release export; historical source identity retained separately\n').decode().strip()
    git('update-ref','HEAD',commit)
    if git('status','--porcelain=v1','--untracked-files=all').strip():raise ValueError('Created checkout is not clean')
    if git('rev-list','--count','HEAD').strip()!=b'1':raise ValueError('Unexpected inherited history')
    return {'task':task,'directory':c['directory'],'workspace':str(output),'task_root':str(output/nest),'source_root':c['source_root'],'upstream_commit':c['commit'],'release_commit':commit,'release_tree':tree,'files':len(prepared),'source_records':len(source_records),'clean':True,'inherited_git_history':False}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package',type=Path,default=Path(__file__).resolve().parents[2])
    parser.add_argument('--task',required=True)
    parser.add_argument('--settings',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--show-settings',action='store_true',
                        help='List only the settings required by this task; no export or execution')
    args=parser.parse_args()
    try:
        if args.show_settings:
            package=args.package.resolve()
            rows=json.loads((package/'pipelines/tasks/registry.json').read_text())['rows']
            row=next((r for r in rows if r['task_key']==args.task),None)
            if row is None:raise ValueError('Unknown task: '+args.task)
            directory=(package/row['directory']).resolve()
            if not directory.is_relative_to(package):raise ValueError('Unsafe task directory')
            tokens=set()
            for path in directory.rglob('*'):
                if path.is_file() and not path.is_symlink():
                    tokens.update(t.decode() for t in re.findall(rb'__OMNI_[A-Z0-9_]+__',path.read_bytes()))
            schema=json.loads((package/'pipelines/tasks/configuration/schema.json').read_text())['settings']
            print(json.dumps({'task':args.task,'settings':{key:schema[key] for key in sorted(tokens)}}))
        else:
            if args.output is None:parser.error('--output is required for export')
            settings=json.loads(args.settings.read_text()) if args.settings else {}
            print(json.dumps(prepare(args.package,args.task,settings,args.output)))
    except (ValueError,KeyError,FileNotFoundError) as error:
        parser.exit(1,str(error)+'\n')

if __name__=='__main__':main()
