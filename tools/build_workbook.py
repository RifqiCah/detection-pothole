from pathlib import Path
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill, Border, Side, Alignment
from openpyxl.worksheet.datavalidation import DataValidation

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT = PROJECT_ROOT / 'manualisasi' / 'Manualisasi_Pothole_Baseline_Augmented_8x8.xlsx'
OUT.parent.mkdir(parents=True, exist_ok=True)
wb=Workbook(); guide=wb.active; guide.title='Panduan'; base=wb.create_sheet('Baseline 8x8'); aug=wb.create_sheet('Augmented 8x8'); summary=wb.create_sheet('Ringkasan')
thin=Side(style='thin',color='B7C9D6'); border=Border(left=thin,right=thin,top=thin,bottom=thin)
title=PatternFill('solid',fgColor='1F4E78'); section=PatternFill('solid',fgColor='2F75B5'); header=PatternFill('solid',fgColor='00A6A6'); inp=PatternFill('solid',fgColor='FFF2CC'); calc=PatternFill('solid',fgColor='E2F0D9'); note=PatternFill('solid',fgColor='F2F2F2'); warn=PatternFill('solid',fgColor='FCE4D6'); lab=PatternFill('solid',fgColor='D9EAF7')
def cell(ws,addr,v,kind='body'):
    x=ws[addr]; x.value=v; x.border=border; x.alignment=Alignment(vertical='center',horizontal='center' if kind in ('input','calc','head') else 'left',wrap_text=True)
    if kind=='title': x.fill=title;x.font=Font(color='FFFFFF',bold=True,size=16)
    elif kind=='section': x.fill=section;x.font=Font(color='FFFFFF',bold=True)
    elif kind=='head': x.fill=header;x.font=Font(color='FFFFFF',bold=True)
    elif kind=='input': x.fill=inp
    elif kind=='calc': x.fill=calc
    elif kind=='note': x.fill=note
    elif kind=='warn': x.fill=warn
    elif kind=='lab': x.fill=lab;x.font=Font(bold=True)
    return x
def merge(ws,r,v,kind='section'):
    ws.merge_cells(r);cell(ws,r.split(':')[0],v,kind)
def widths(ws,n=26):
    ws.sheet_view.showGridLines=False
    for i in range(1,n+1): ws.column_dimensions[chr(64+i) if i<27 else 'Z'].width=12
    ws.column_dimensions['A'].width=22
def matrix(ws,row,col,data,kind='input'):
    for r,a in enumerate(data):
        for c,v in enumerate(a): cell(ws,ws.cell(row+r,col+c).coordinate,v,kind)
src=[[178,181,177,172,169,175,180,182],[176,174,169,160,154,165,174,178],[173,168,149,120,112,132,163,176],[171,157,110,64,58,92,148,173],[174,155,105,52,48,85,145,171],[176,163,130,86,80,109,154,175],[180,174,162,145,138,151,170,179],[182,180,176,171,168,173,180,183]]
kernel=[[-1,0,1],[-2,0,2],[-1,0,1]]
headers=['ID','GT','F1','F2','F3','F4','Conf.','Pred','Px1','Py1','Px2','Py2','GTx1','GTy1','GTx2','GTy2','Ix1','Iy1','Ix2','Iy2','Inter','Union','IoU','TP','FP','FN']
evals=[['T1',1,.9,.5,.7,.5,.2,.3,.6,.7,.22,.32,.62,.72],['T2',1,.7,.4,.6,.45,.1,.2,.5,.6,.12,.22,.52,.62],['T3',0,.1,.05,.1,.05,.3,.3,.45,.45,0,0,0,0],['T4',1,.4,.2,.35,.2,.35,.35,.7,.7,.15,.15,.4,.4],['T5',0,.15,.1,.15,.08,.1,.1,.25,.25,0,0,0,0],['T6',1,.8,.45,.7,.45,.4,.1,.75,.55,.42,.12,.72,.52]]

# guide
widths(guide,12); merge(guide,'A1:L1','Manualisasi Deteksi Pothole 8×8 — Baseline vs Augmented','title');merge(guide,'A3:L3','Tujuan');merge(guide,'A4:L4','Workbook interaktif dari input sampai evaluasi. Semua hasil turunan memakai formula Excel.','note');merge(guide,'A6:F6','Cara menggunakan')
for i,t in enumerate(['1. Edit sel kuning: input piksel, bobot checkpoint sintetis, dan data evaluasi.','2. Sel hijau adalah hasil formula; tekan F9 bila diperlukan.','3. Baseline memakai citra asli tanpa augmentasi.','4. Augmented membuat rotasi, blur, brightness, lalu dapat dipilih untuk diamati.','5. Evaluasi memakai confidence, IoU, TP/FP/FN, precision, recall, F1.']): merge(guide,f'A{7+i}:F{7+i}',t,'note')
merge(guide,'H6:L6','Legenda');merge(guide,'H7:L7','Kuning = input dapat diedit','input');merge(guide,'H8:L8','Hijau = formula aktif','calc');merge(guide,'H9:L9','Biru = parameter/judul','lab');merge(guide,'A13:L13','Batasan penting');merge(guide,'A14:L14','Checkpoint di workbook ini sintetis/buatan tangan; bukan best.pt, best_f1.pt, atau bobot YOLO asli. Model 8×8 ini hanya sarana manualisasi edukatif.','warn')
merge(guide,'A16:L16','Mekanisme eksperimen proyek');merge(guide,'A17:L17','Baseline: 99 citra asli. Augmented: original + rotasi 90° + blur + brightness = 99×4=396. Validation dan test tetap citra original/tidak diaugmentasi.','note')
for j,h in enumerate(['Tahap','Rumus','Keterangan'],1):cell(guide,guide.cell(19,j).coordinate,h,'head')
for i,row in enumerate([['Normalisasi','=Piksel/255','0–255 menjadi 0–1'],['Konvolusi','=SUMPRODUCT(jendela,kernel)','Ekstraksi fitur'],['ReLU','=MAX(0,konvolusi)','Aktivasi'],['Pooling','=MAX(blok)','Ringkas fitur'],['Softmax','=EXP(logit P)/(EXP(logit N)+EXP(logit P))','Confidence'],['Checkpoint','=INDEX(Epoch,MATCH(MAX(F1),F1,0))','F1 validasi tertinggi'],['IoU','=Intersection/Union','Kecocokan kotak'],['F1','=2*P*R/(P+R)','Metrik evaluasi']],20):
    for j,v in enumerate(row,1):cell(guide,guide.cell(i,j).coordinate,v,'calc' if j==2 else 'body')

def build(ws,augmented=False):
    widths(ws); ws.freeze_panes='B5'; merge(ws,'A1:Z1',('Augmented — 4 Varian Latih → Mini Model 8×8 → Evaluasi' if augmented else 'Baseline — Citra Asli → Mini Model 8×8 → Evaluasi'),'title')
    cell(ws,'A3','Citra sumber latih','lab');cell(ws,'B3',99,'input');cell(ws,'D3','Varian/citra' if augmented else 'Augmentasi','lab');cell(ws,'E3',4 if augmented else 'Tidak ada','input');cell(ws,'G3','Total citra latih','lab');cell(ws,'H3','=B3*E3' if augmented else '=B3','calc');merge(ws,'A4:K4','Validation/Test memakai citra original. Semua checkpoint di sheet ini sintetis, bukan checkpoint model asli.','warn')
    merge(ws,'A5:I5','1. INPUT grayscale 8×8');matrix(ws,6,2,src)
    if augmented:
        merge(ws,'A16:I16','2A. Rotasi 90° = INDEX(input)');
        for r in range(8):
            for c in range(8): cell(ws,ws.cell(17+r,2+c).coordinate,'=INDEX($B$6:$I$13,8-(COLUMN()-COLUMN($B$17)),ROW()-ROW($B$17)+1)','calc')
        merge(ws,'A27:I27','2B. Blur 3×3 = AVERAGE(jendela)')
        for r in range(8):
            for c in range(8): cell(ws,ws.cell(28+r,2+c).coordinate,'=AVERAGE(INDEX($B$6:$I$13,MAX(1,ROW()-ROW($B$28)),MAX(1,COLUMN()-COLUMN($B$28))):INDEX($B$6:$I$13,MIN(8,ROW()-ROW($B$28)+2),MIN(8,COLUMN()-COLUMN($B$28)+2)))','calc')
        merge(ws,'A38:I38','2C. Brightness = MIN(255,MAX(0,input+offset))');cell(ws,'K39',20,'input');cell(ws,'J39','Offset','lab')
        for r in range(8):
            for c in range(8): cell(ws,ws.cell(39+r,2+c).coordinate,f'=MIN(255,MAX(0,{ws.cell(6+r,2+c).coordinate}+$K$39))','calc')
        merge(ws,'A49:I49','3. Pilih varian untuk diamati');cell(ws,'A50','Varian','lab');cell(ws,'B50','Original','input');dv=DataValidation(type='list',formula1='"Original,Rotasi 90,Blur 3x3,Brightness"');ws.add_data_validation(dv);dv.add(ws['B50']);merge(ws,'A52:I52','Citra terpilih')
        for r in range(8):
            for c in range(8):
                refs=[ws.cell(6+r,2+c).coordinate,ws.cell(17+r,2+c).coordinate,ws.cell(28+r,2+c).coordinate,ws.cell(39+r,2+c).coordinate];cell(ws,ws.cell(53+r,2+c).coordinate,f'=IF($B$50="Original",{refs[0]},IF($B$50="Rotasi 90",{refs[1]},IF($B$50="Blur 3x3",{refs[2]},{refs[3]})))','calc')
        normrow,convrow,relrow,poolrow,vecrow,ckrow,validrow,evalrow,totrow,metrow=64,69,77,85,89,85,95,104,113,115
    else: normrow,convrow,relrow,poolrow,vecrow,ckrow,validrow,evalrow,totrow,metrow=16,10,18,26,30,26,36,45,54,56
    merge(ws,f'A{normrow-1}:I{normrow-1}','4. Normalisasi = piksel/255')
    origin=53 if augmented else 6
    for r in range(8):
        for c in range(8): cell(ws,ws.cell(normrow+r,2+c).coordinate,f'={ws.cell(origin+r,2+c).coordinate}/255','calc')
    kernelrow=normrow if augmented else 6
    merge(ws,f'K{kernelrow-1}:M{kernelrow-1}','Kernel Sobel 3×3');matrix(ws,kernelrow,11,kernel)
    merge(ws,f'K{convrow-1}:P{convrow-1}','5. Konvolusi 6×6 = SUMPRODUCT')
    for r in range(6):
        for c in range(6): cell(ws,ws.cell(convrow+r,11+c).coordinate,f'=SUMPRODUCT({ws.cell(normrow+r,2+c).coordinate}:{ws.cell(normrow+r+2,2+c+2).coordinate},$K${kernelrow}:$M${kernelrow+2})','calc')
    merge(ws,f'K{relrow-1}:P{relrow-1}','6. ReLU = MAX(0,konvolusi)')
    for r in range(6):
        for c in range(6): cell(ws,ws.cell(relrow+r,11+c).coordinate,f'=MAX(0,{ws.cell(convrow+r,11+c).coordinate})','calc')
    merge(ws,f'K{poolrow-1}:L{poolrow-1}','7. Max Pooling 3×3 → 2×2')
    for addr,form in [('K'+str(poolrow),f'=MAX(K{relrow}:M{relrow+2})'),('L'+str(poolrow),f'=MAX(N{relrow}:P{relrow+2})'),('K'+str(poolrow+1),f'=MAX(K{relrow+3}:M{relrow+5})'),('L'+str(poolrow+1),f'=MAX(N{relrow+3}:P{relrow+5})')]:cell(ws,addr,form,'calc')
    merge(ws,f'K{vecrow-1}:L{vecrow-1}','8. Vektor fitur')
    for i,x in enumerate([f'=K{poolrow}',f'=L{poolrow}',f'=K{poolrow+1}',f'=L{poolrow+1}']):cell(ws,f'K{vecrow+i}',x,'calc')
    merge(ws,f'N{ckrow-1}:P{ckrow-1}','9. CHECKPOINT SINTETIS');
    for j,h in enumerate(['Fitur','Normal','Pothole'],14):cell(ws,ws.cell(ckrow,j).coordinate,h,'head')
    wN=[-.7,-.2,-.5,-.3];wP=[.9,.4,.7,.5] if not augmented else [.8,.5,.6,.4]
    for i in range(4):cell(ws,f'N{ckrow+1+i}',f'=K{vecrow+i}','calc');cell(ws,f'O{ckrow+1+i}',wN[i],'input');cell(ws,f'P{ckrow+1+i}',wP[i],'input')
    cell(ws,f'N{ckrow+5}','Bias','lab');cell(ws,f'O{ckrow+5}',.2,'input');cell(ws,f'P{ckrow+5}',-.15,'input');cell(ws,f'N{ckrow+7}','Logit','lab');cell(ws,f'O{ckrow+7}',f'=SUMPRODUCT(N{ckrow+1}:N{ckrow+4},O{ckrow+1}:O{ckrow+4})+O{ckrow+5}','calc');cell(ws,f'P{ckrow+7}',f'=SUMPRODUCT(N{ckrow+1}:N{ckrow+4},P{ckrow+1}:P{ckrow+4})+P{ckrow+5}','calc');cell(ws,f'N{ckrow+9}','Confidence min','lab');cell(ws,f'O{ckrow+9}',.5,'input');cell(ws,f'N{ckrow+10}','IoU min','lab');cell(ws,f'O{ckrow+10}',.5,'input');cell(ws,f'N{ckrow+11}','P(pothole)','lab');cell(ws,f'O{ckrow+11}',f'=EXP(P{ckrow+7})/(EXP(O{ckrow+7})+EXP(P{ckrow+7}))','calc')
    merge(ws,f'A{validrow-1}:H{validrow-1}','10. Seleksi checkpoint dengan F1 validasi (contoh sintetis)');
    for j,h in enumerate(['Epoch','TP','FP','FN','Precision','Recall','F1','Status'],1):cell(ws,ws.cell(validrow,j).coordinate,h,'head')
    for i,(tp,fp,fn) in enumerate([(10,4,5),(11,5,4),(12,3,5),(11,2,6)]):
        r=validrow+1+i
        for j,v in enumerate([i+1,tp,fp,fn],1):cell(ws,ws.cell(r,j).coordinate,v,'input')
        cell(ws,f'E{r}',f'=B{r}/(B{r}+C{r})','calc');cell(ws,f'F{r}',f'=B{r}/(B{r}+D{r})','calc');cell(ws,f'G{r}',f'=2*E{r}*F{r}/(E{r}+F{r})','calc');cell(ws,f'H{r}',f'=IF(G{r}=MAX($G${validrow+1}:$G${validrow+4}),"Dipilih","")','calc')
    cell(ws,f'A{validrow+6}','Epoch checkpoint','lab');cell(ws,f'B{validrow+6}',f'=INDEX(A{validrow+1}:A{validrow+4},MATCH(MAX(G{validrow+1}:G{validrow+4}),G{validrow+1}:G{validrow+4},0))','calc')
    merge(ws,f'A{evalrow-1}:Z{evalrow-1}','11. Evaluasi test (test selalu original)')
    for j,h in enumerate(headers,1):cell(ws,ws.cell(evalrow,j).coordinate,h,'head')
    for i,e in enumerate(evals):
        r=evalrow+1+i
        for j,v in enumerate(e[:6],1):cell(ws,ws.cell(r,j).coordinate,v,'input')
        cell(ws,f'G{r}',f'=EXP(SUMPRODUCT(C{r}:F{r},$P${ckrow+1}:$P${ckrow+4})+$P${ckrow+5})/(EXP(SUMPRODUCT(C{r}:F{r},$O${ckrow+1}:$O${ckrow+4})+$O${ckrow+5})+EXP(SUMPRODUCT(C{r}:F{r},$P${ckrow+1}:$P${ckrow+4})+$P${ckrow+5}))','calc');cell(ws,f'H{r}',f'=IF(G{r}>=$O${ckrow+9},1,0)','calc')
        for j,v in enumerate(e[6:],9):cell(ws,ws.cell(r,j).coordinate,v,'input')
        for col,formula in zip(range(17,27),[f'=IF(B{r}=0,0,MAX(I{r},M{r}))',f'=IF(B{r}=0,0,MAX(J{r},N{r}))',f'=IF(B{r}=0,0,MIN(K{r},O{r}))',f'=IF(B{r}=0,0,MIN(L{r},P{r}))',f'=MAX(0,S{r}-Q{r})*MAX(0,T{r}-R{r})',f'=IF(B{r}=0,0,(K{r}-I{r})*(L{r}-J{r})+(O{r}-M{r})*(P{r}-N{r})-U{r})',f'=IFERROR(U{r}/V{r},0)',f'=IF(AND(B{r}=1,H{r}=1,W{r}>=$O${ckrow+10}),1,0)',f'=IF(AND(H{r}=1,X{r}=0),1,0)',f'=IF(AND(B{r}=1,X{r}=0),1,0)']):cell(ws,ws.cell(r,col).coordinate,formula,'calc')
    cell(ws,f'A{totrow}','TOTAL','lab');cell(ws,f'X{totrow}',f'=SUM(X{evalrow+1}:X{evalrow+6})','calc');cell(ws,f'Y{totrow}',f'=SUM(Y{evalrow+1}:Y{evalrow+6})','calc');cell(ws,f'Z{totrow}',f'=SUM(Z{evalrow+1}:Z{evalrow+6})','calc')
    for a,l,f in [('A','Precision',f'=IFERROR(X{totrow}/(X{totrow}+Y{totrow}),0)'),('D','Recall',f'=IFERROR(X{totrow}/(X{totrow}+Z{totrow}),0)'),('G','F1 Test',f'=2*B{metrow}*E{metrow}/(B{metrow}+E{metrow})'),('J','Mean IoU TP',f'=IFERROR(AVERAGEIF(X{evalrow+1}:X{evalrow+6},1,W{evalrow+1}:W{evalrow+6}),0)')]:cell(ws,f'{a}{metrow}',l,'lab');cell(ws,f'{chr(ord(a)+1)}{metrow}',f,'calc')
build(base);build(aug,True)
widths(summary,10);merge(summary,'A1:J1','Ringkasan Mekanisme & Evaluasi 8×8','title');merge(summary,'A3:J3','Checkpoint sintetis/buatan tangan — bukan YOLO asli. Semua ringkasan mengambil nilai dengan formula.','warn')
for j,h in enumerate(['Aspek','Baseline','Augmented','Δ Aug−Base'],1):cell(summary,summary.cell(5,j).coordinate,h,'head')
for i,(a,b,c,d) in enumerate([('Total citra latih',"='Baseline 8x8'!H3","='Augmented 8x8'!H3",'=C6-B6'),('Epoch checkpoint',"='Baseline 8x8'!B42","='Augmented 8x8'!B101",''),('Precision test',"='Baseline 8x8'!B56","='Augmented 8x8'!B115",'=C8-B8'),('Recall test',"='Baseline 8x8'!E56","='Augmented 8x8'!E115",'=C9-B9'),('F1 test',"='Baseline 8x8'!H56","='Augmented 8x8'!H115",'=C10-B10'),('Mean IoU TP',"='Baseline 8x8'!K56","='Augmented 8x8'!K115",'=C11-B11')],6):
    for j,v in enumerate([a,b,c,d],1):cell(summary,summary.cell(i,j).coordinate,v,'lab' if j==1 else 'calc')
merge(summary,'A14:J14','Inti perbedaan');merge(summary,'A15:J15','Baseline langsung memakai input 8×8 asli. Augmented menggandakan data menjadi original + rotasi + blur + brightness; selector di sheet augmented hanya untuk mengamati satu varian secara manual.','note')
wb.calculation.fullCalcOnLoad=True;wb.calculation.forceFullCalc=True;wb.calculation.calcMode='auto';wb.save(OUT)
print(OUT)
