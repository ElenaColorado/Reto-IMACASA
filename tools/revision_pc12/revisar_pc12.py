"""Revisión local PC12, modo B. Ejecutar desde la raíz del repo.
No abre las fotos de test ni modifica fuentes. Las propuestas no son etiquetas confirmadas.
"""
import argparse
import csv
import json
import os
from pathlib import Path
from collections import Counter, defaultdict
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageOps, ImageTk
import numpy as np
import pillow_heif
pillow_heif.register_heif_opener()


def read_csv(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def key(name):
    return Path(name).stem.casefold()


def atomic(p, value):
    tmp = p.with_name(p.name+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(tmp,p)


def parse_boxes(text):
    boxes=[]
    for line in text.strip().splitlines():
        if not line.strip(): continue
        c,x,y,w,h=map(float,line.split())
        if c != 0 or w <= 0 or h <= 0: raise ValueError('Caja inválida')
        b=(max(0,x-w/2),max(0,y-h/2),min(1,x+w/2),min(1,y+h/2))
        if b[2]>b[0] and b[3]>b[1]: boxes.append(b)
    return boxes


def setup(source, repo):
    inv=Path(__file__).with_name('inventario_original_pc12.csv')
    rows=read_csv(inv)
    old=repo/'data/processed/roi_v2'
    frozen=read_csv(old/'splits.csv')
    locks={}
    val_keys=set()
    test_keys=set()
    for r in frozen:
        g=r['grupo_fisico']; s=r['split']
        if g in locks and locks[g]!=s: raise ValueError('Fuga en split anterior')
        locks[g]=s
        if s=='val': val_keys.add(key(r['imagen']))
        if s=='test': test_keys.add(key(r['imagen']))
    if len(val_keys)!=54 or len(test_keys)!=42: raise ValueError('No se reconoce el split congelado V2')
    test_groups={g for g,s in locks.items() if s=='test'}
    # Índice de propuestas recientes: cajas ROI se transformarán a foto original.
    proposals={}
    for base in (repo/'data/processed/roi_v2', repo/'data/processed/roi_v3', source/'dataset_ampliado_v3'):
        meta=base/'meta/roi_params.json'
        if not meta.is_file(): continue
        try: infos=json.loads(meta.read_text(encoding='utf-8-sig'))
        except Exception: continue
        for split in ('train','val'):
            for p in (base/'labels'/split).glob('*.txt'):
                k=key(p.name)
                info=infos.get(p.stem) or infos.get(p.stem+'.jpg') or infos.get(k)
                if info and k not in test_keys:
                    proposals[k]=(p,info)
    wanted={r['nombre_original'].casefold() for r in rows}
    candidates=defaultdict(list)
    for directory, dirs, files in os.walk(source):
        dirs[:]=[d for d in dirs if not d.casefold().startswith(('dataset_', '_trabajo', 'previsualizacion', 'anotaciones')) and d not in ('yolo','runs','meta')]
        for f in files:
            if f.casefold() in wanted:
                candidates[f.casefold()].append(Path(directory)/f)
    # Copias JPG limpias de la clasificación anterior, si falta una fuente original.
    fallback=defaultdict(list)
    for d in ('por_categoria','revisar'):
        for p in (source/'dataset_revisado_claude'/d).rglob('*'):
            if p.is_file() and p.suffix.lower() in ('.jpg','.jpeg','.png'):
                fallback[key(p.name)].append(p)
    records=[]; counts=Counter()
    for r in rows:
        n=r['nombre_original']; k=key(n); g=r['id_machete_provisional']
        if r['categoria_sugerida']=='DUPLICADO': counts['duplicado']+=1;continue
        if g in test_groups or k in test_keys: counts['test reservado']+=1;continue
        if locks.get(g)=='val' and k not in val_keys: counts['reserva de val']+=1;continue
        if not g: counts['sin grupo']+=1;continue
        choices=candidates.get(n.casefold(),[])
        direct=source/r['ruta_en_carpeta']
        if direct in choices: path=direct
        elif choices: path=min(choices,key=lambda p:(len(p.parts),str(p)))
        elif fallback.get(k): path=min(fallback[k],key=lambda p:(len(p.parts),str(p)))
        else: counts['sin archivo']+=1;continue
        r=dict(r, path=str(path), split='val' if k in val_keys else 'train', warning='Copias de tamaño distinto: comprobar' if len({p.stat().st_size for p in choices})>1 else '')
        records.append(r);counts[r['split']]+=1
    print('Inventario:',len(rows),'|',dict(counts),flush=True)
    print('Test bloqueado:',len(test_groups),'grupos; 42 fotos de evaluación reservadas.',flush=True)
    if not records: raise ValueError('No se encontraron fotos. Selecciona la carpeta que contiene los originales y dataset_revisado_claude.')
    return records,proposals,counts


def suggested(row, im, proposals):
    k=key(row['nombre_original']); w,h=im.size
    if k in proposals:
        p,info=proposals[k]
        try:
            if (w,h)!=(int(info['W']),int(info['H'])): raise ValueError('Dimensiones distintas')
            m=np.vstack([np.asarray(info['M'],float),[0,0,1]])
            inv=np.linalg.inv(m)
            rw,rh=info['roi_w'],info['roi_h']
            result=[]
            for a,b,c,d in parse_boxes(p.read_text(encoding='utf-8-sig')):
                corners=np.array([[a*rw,b*rh,1],[c*rw,b*rh,1],[c*rw,d*rh,1],[a*rw,d*rh,1]])@inv.T
                x1,y1=corners[:,:2].min(axis=0);x2,y2=corners[:,:2].max(axis=0)
                box=(max(0,x1/w),max(0,y1/h),min(1,x2/w),min(1,y2/h))
                if box[2]>box[0] and box[3]>box[1]:result.append(box)
            return result,'Propuesta ROI anterior convertida a foto completa'
        except Exception: pass
    try:return parse_boxes(row['cajas_yolo']),'Propuesta original de IA (verificar orientación y posición)'
    except Exception:return [],'Sin propuesta válida'


class App:
    def __init__(self,root,rows,proposals,out,counts):
        self.root=root;self.rows=rows;self.proposals=proposals;self.out=out;self.counts=counts
        out.mkdir(parents=True,exist_ok=True);self.statefile=out/'sesion.json'
        self.state=json.loads(self.statefile.read_text(encoding='utf-8')) if self.statefile.exists() else {}
        self.im=None;self.boxes=[];self.drag=None;self.zoom=1;self.dirty=False;self.current=None
        root.title('IMACASA PC12 | Revisión humana B');root.geometry('1280x850');root.minsize(850,600)
        try:root.state('zoomed')
        except tk.TclError:pass
        head=ttk.Frame(root,padding=8);head.pack(fill='x')
        ttk.Label(head,text='PC12 · Una clase: defecto · Revisar antes de guardar',font=('Segoe UI',15,'bold')).pack(anchor='w')
        bar=ttk.Frame(head);bar.pack(fill='x',pady=4)
        self.filter=tk.StringVar(value='Train: posibles defectos');cb=ttk.Combobox(bar,textvariable=self.filter,state='readonly',width=30,values=['Train: posibles defectos','Train: posibles OK','Train: todas','Validación reservada','Todas revisables','Guardadas']);cb.pack(side='left');cb.bind('<<ComboboxSelected>>',lambda e:self.refresh())
        self.pending=tk.BooleanVar(value=True);ttk.Checkbutton(bar,text='Solo pendientes',variable=self.pending,command=self.refresh).pack(side='left',padx=6)
        ttk.Button(bar,text='Anterior',command=lambda:self.move(-1)).pack(side='left');ttk.Button(bar,text='Siguiente',command=lambda:self.move(1)).pack(side='left',padx=4)
        self.stat=ttk.Label(bar);self.stat.pack(side='right')
        self.info=ttk.Label(head,wraplength=1200);self.info.pack(anchor='w')
        self.desc=ttk.Label(head,wraplength=1200);self.desc.pack(anchor='w')
        foot=ttk.Frame(root,padding=8);foot.pack(side='bottom',fill='x')
        actions=ttk.Frame(foot);actions.pack(fill='x')
        for title,cmd in [('D: DEFECTO + cajas',lambda:self.save('DEFECTO')),('O: OK sin cajas',lambda:self.save('OK')),('U: DUDOSO',lambda:self.save('DUDOSO')),('X: Fuera de PC12 / inutilizable',lambda:self.save('EXCLUIDO')),('Deshacer',self.undo),('Borrar cajas',self.clear)]:ttk.Button(actions,text=title,command=cmd).pack(side='left',padx=3)
        zoom=ttk.Frame(foot);zoom.pack(fill='x',pady=4)
        for title,cmd in [('Ajustar',lambda:self.set_zoom(1)),('Zoom +',lambda:self.set_zoom(self.zoom*1.5)),('Zoom -',lambda:self.set_zoom(self.zoom/1.5)),('Zoom a caja',self.focus_box),('Ocultar / mostrar cajas',self.toggle)]:ttk.Button(zoom,text=title,command=cmd).pack(side='left',padx=3)
        self.msg=ttk.Label(zoom);self.msg.pack(side='left',padx=8)
        ttk.Label(foot,text='Arrastra para dibujar; clic derecho dentro de una caja para quitarla. D/O/U/X guardan y avanzan. No marques sombras, mesa, orificios o remaches normales.').pack(anchor='w')
        frame=ttk.Frame(root);frame.pack(fill='both',expand=True,padx=8)
        self.canvas=tk.Canvas(frame,bg='#20242b',highlightthickness=0,cursor='crosshair');self.canvas.grid(row=0,column=0,sticky='nsew');frame.rowconfigure(0,weight=1);frame.columnconfigure(0,weight=1)
        xs=ttk.Scrollbar(frame,orient='horizontal',command=self.canvas.xview);xs.grid(row=1,column=0,sticky='ew');ys=ttk.Scrollbar(frame,orient='vertical',command=self.canvas.yview);ys.grid(row=0,column=1,sticky='ns');self.canvas.configure(xscrollcommand=xs.set,yscrollcommand=ys.set)
        self.show=True
        self.canvas.bind('<ButtonPress-1>',self.start);self.canvas.bind('<B1-Motion>',self.motion);self.canvas.bind('<ButtonRelease-1>',self.end);self.canvas.bind('<Button-3>',self.delete_box);self.canvas.bind('<Configure>',lambda e:self.render() if self.im is not None and not self.drag else None)
        for char,status in [('d','DEFECTO'),('o','OK'),('u','DUDOSO'),('x','EXCLUIDO')]:root.bind('<KeyPress-'+char+'>',lambda e,s=status:self.save(s) if not isinstance(e.widget,ttk.Combobox) else None)
        root.protocol('WM_DELETE_WINDOW',self.close);self.refresh()
    def allow(self):return not self.dirty or messagebox.askyesno('Cambios sin guardar','¿Descartar los cambios sin guardar de esta foto?')
    def refresh(self):
        if not self.allow():return
        f=self.filter.get(); self.view=[]
        for r in self.rows:
            n=r['nombre_original']; good=r['categoria_sugerida']=='BUENO' and r['coincide_con_previa']!='no'
            if f=='Guardadas': keep=n in self.state
            elif f=='Validación reservada':keep=r['split']=='val'
            elif f=='Todas revisables':keep=True
            else:keep=r['split']=='train' and (f=='Train: todas' or (good if f=='Train: posibles OK' else not good))
            if keep and (f=='Guardadas' or not self.pending.get() or n not in self.state):self.view.append(r)
        self.view.sort(key=lambda r:(r['id_machete_provisional'],r['nombre_original']));self.i=0;self.load()
    def move(self,n):
        if self.allow() and self.view:self.i=max(0,min(len(self.view)-1,self.i+n));self.load()
    def load(self):
        self.dirty=False;self.drag=None;self.im=None;self.boxes=[];self.current=None;self.canvas.delete('all');self.zoom=1;self.show=True
        cnt=Counter(v['estado'] for v in self.state.values());self.stat.config(text=f'{self.i+1 if self.view else 0}/{len(self.view)} | Revisadas {len(self.state)}/{len(self.rows)} | D {cnt["DEFECTO"]} · OK {cnt["OK"]}')
        if not self.view:self.info.config(text='No quedan fotos en este filtro. Selecciona otro.');self.desc.config(text='');return
        self.current=r=self.view[self.i];n=r['nombre_original'];s=self.state.get(n,{})
        self.info.config(text=f'{n} | Grupo provisional {r["id_machete_provisional"]} | {r["split"]} | IA: {r["categoria_sugerida"]} | Drive: {r["clasificacion_previa"] or "sin etiqueta"} | {r["warning"]}')
        try:
            with Image.open(r['path']) as im:self.im=ImageOps.exif_transpose(im).convert('RGB')
            self.boxes,origin=suggested(r,self.im,self.proposals)
            if s:self.boxes=[tuple(b) for b in s.get('cajas',[])];origin='Revisión guardada: '+s['estado']
            self.desc.config(text=origin+' | '+r['observaciones']);self.render();self.canvas.xview_moveto(0);self.canvas.yview_moveto(0);self.canvas.focus_set()
        except Exception as e:self.im=None;self.desc.config(text='No se pudo abrir: '+str(e))
    def set_zoom(self,z):self.zoom=max(1,min(6,z));self.render()
    def focus_box(self):
        if not self.boxes:return
        a,b,c,d=self.boxes[0];self.set_zoom(3)
        self.canvas.xview_moveto(max(0,min(1,((a+c)/2*self.dw+self.ox-self.canvas.winfo_width()/2)/max(self.dw,self.canvas.winfo_width()))))
        self.canvas.yview_moveto(max(0,min(1,((b+d)/2*self.dh+self.oy-self.canvas.winfo_height()/2)/max(self.dh,self.canvas.winfo_height()))))
    def toggle(self):self.show=not self.show;self.render()
    def render(self):
        if self.im is None:return
        w,h=self.im.size;cw=max(50,self.canvas.winfo_width());ch=max(50,self.canvas.winfo_height());scale=min(cw/w,ch/h)*self.zoom;self.dw=max(1,round(w*scale));self.dh=max(1,round(h*scale));self.ox=max(0,(cw-self.dw)//2);self.oy=max(0,(ch-self.dh)//2)
        self.photo=ImageTk.PhotoImage(self.im.resize((self.dw,self.dh),Image.Resampling.BILINEAR));self.canvas.delete('all');self.canvas.create_image(self.ox,self.oy,anchor='nw',image=self.photo);self.canvas.config(scrollregion=(0,0,max(cw,self.dw),max(ch,self.dh)))
        if self.show:
            for a,b,c,d in self.boxes:self.canvas.create_rectangle(self.ox+a*self.dw,self.oy+b*self.dh,self.ox+c*self.dw,self.oy+d*self.dh,outline='#ff5252',width=2)
        self.msg.config(text=f'{len(self.boxes)} cajas | {w} × {h} px')
    def point(self,e):return max(0,min(1,(self.canvas.canvasx(e.x)-self.ox)/self.dw)),max(0,min(1,(self.canvas.canvasy(e.y)-self.oy)/self.dh))
    def start(self,e):
        if self.im is None:return
        x,y=self.canvas.canvasx(e.x),self.canvas.canvasy(e.y)
        if not (self.ox<=x<=self.ox+self.dw and self.oy<=y<=self.oy+self.dh):return
        self.drag=self.point(e);self.temp=self.canvas.create_rectangle(x,y,x,y,outline='yellow',width=2)
    def motion(self,e):
        if self.drag is not None:
            a,b=self.drag;c,d=self.point(e);self.canvas.coords(self.temp,self.ox+a*self.dw,self.oy+b*self.dh,self.ox+c*self.dw,self.oy+d*self.dh)
    def end(self,e):
        if self.drag is None:return
        a,b=self.drag;c,d=self.point(e);self.drag=None
        if abs(c-a)*self.dw>=3 and abs(d-b)*self.dh>=3:self.boxes.append((min(a,c),min(b,d),max(a,c),max(b,d)));self.dirty=True;self.show=True
        self.render()
    def delete_box(self,e):
        if self.im is None:return
        x,y=self.point(e)
        for i in range(len(self.boxes)-1,-1,-1):
            a,b,c,d=self.boxes[i]
            if a<=x<=c and b<=y<=d:self.boxes.pop(i);self.dirty=True;self.render();break
    def undo(self):
        if self.boxes:self.boxes.pop();self.dirty=True;self.render()
    def clear(self):self.boxes=[];self.dirty=True;self.render()
    def save(self,status):
        if self.current is None:return
        if status in ('OK','DEFECTO') and self.im is None:return
        if status=='DEFECTO' and not self.boxes:messagebox.showwarning('Falta caja','Dibuja al menos una caja sobre el defecto visible.');return
        if status=='OK' and self.boxes:messagebox.showwarning('Hay cajas','Elimina las cajas incorrectas antes de confirmar OK.');return
        r=self.current;n=r['nombre_original'];boxes=self.boxes if status=='DEFECTO' else []
        self.state[n]={'estado':status,'grupo':r['id_machete_provisional'],'split':r['split'],'cajas':boxes,'fuente':r['path'],'dimensiones':list(self.im.size) if self.im is not None else None,'categoria_ia':r['categoria_sugerida']}
        try:atomic(self.statefile,self.state);self.write_manifest()
        except Exception as e:messagebox.showerror('Error al guardar',str(e));return
        self.dirty=False
        if self.pending.get() and self.filter.get()!='Guardadas':self.view.pop(self.i);self.i=min(self.i,max(0,len(self.view)-1));self.load()
        else:self.move(1)
    def write_manifest(self):
        with (self.out/'revision.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f);w.writerow(['archivo','grupo_provisional','split','estado','n_cajas','fuente'])
            for n,s in sorted(self.state.items()):w.writerow([n,s['grupo'],s['split'],s['estado'],len(s['cajas']),s['fuente']])
    def close(self):
        if self.allow():self.root.destroy()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('source',type=Path);args=ap.parse_args()
    repo=Path.cwd();source=args.source.resolve();rows,proposals,counts=setup(source,repo)
    out=repo/'data/processed/revision_humana_pc12';out.mkdir(parents=True,exist_ok=True)
    atomic(out/'inventario_revision.json',{'counts':dict(counts),'rows':rows})
    root=tk.Tk();App(root,rows,proposals,out,counts);root.mainloop()

if __name__=='__main__':main()
