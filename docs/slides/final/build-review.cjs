// Drive2Sim review cho mentor: 28 slide; mỗi approach gồm method, pipeline, đầu vào cảm biến, kết quả, kết luận; CARLA là phần riêng; bảng booktabs.
// NODE_PATH=<node_modules chứa pptxgenjs, jszip, image-size> node build-review.cjs [out.pptx]
// Hình nghiên cứu giữ attribution. Số đo nhóm lấy từ báo cáo, không dùng số paper làm benchmark.
const fs = require('fs');
const path = require('path');
const PptxGenJS = require('pptxgenjs');
const JSZip = require('jszip');
const {imageSize} = require('image-size');
const OUT = process.argv[2] || path.join(__dirname, 'drive2sim-3dgs-review.pptx');
const F = path.join(__dirname, 'figures');
const V = path.join(F, 'review');
const R = path.join(__dirname, '../../weekly-report/figures/tuan-03');
const LOGO = path.join(V, 'brand-classic.png');
const TOOL = path.join(V, 'tool');
// Token Classic trong frontend/src/styles.css, không dùng palette Workspace.
const C = {bg:'FFFFFF', ink:'000000', muted:'555555', faint:'8A8A8A',
  accent:'0F7A85', soft:'E0F1F2', yellow:'F2B01E', line:'E6E6E6', raised:'F7F7F7',
  stop:'D9484C', info:'1A8FB5'};
const U = {omnire:'https://ziyc.github.io/omnire/',
  mcgs:'https://mcgs-slam.github.io/',
  nurec:'https://research.nvidia.com/labs/sil/projects/instant-nurec/',
  nurecArch:'https://docs.nvidia.com/nurec/basics/how-nurec-works.html',
  carla:'https://carla.readthedocs.io/en/latest/nvidia_nurec/',
  gs:'https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/',
  gut:'https://research.nvidia.com/labs/toronto-ai/3DGUT/'};
const p = new PptxGenJS();
p.layout='LAYOUT_WIDE';p.author='Drive2Sim Team';p.company='Drive2Sim';
p.title='Drive2Sim — Research & Engineering Review';p.lang='vi-VN';
p.subject='Research & Engineering Review — Classic Theme 1';
p.theme={headFontFace:'Calibri',bodyFontFace:'Calibri',lang:'vi-VN'};
let n=0; const slideIndex=[];
function t(s,txt,x,y,w,h,size=18,opts={}) {
  s.addText(txt,{x,y,w,h,fontFace:'Calibri',fontSize:size,color:C.ink,
    margin:0,valign:'mid',paraSpaceAfter:0,...opts});
}
function line(s,x1,y1,x2,y2,color=C.line,width=1) {
  s.addShape(p.ShapeType.line,{x:x1,y:y1,w:x2-x1,h:y2-y1,line:{color,width}});
}
function photo(s,file,x,y,w,h) {
  const d=imageSize(fs.readFileSync(file));const scale=Math.min(w/d.width,h/d.height);
  const fw=d.width*scale,fh=d.height*scale;
  s.addImage({path:file,x:x+(w-fw)/2,y:y+(h-fh)/2,w:fw,h:fh});
}
function fig(s,name,x,y,w,h){photo(s,path.join(F,name),x,y,w,h);}
function visual(s,name,x,y,w,h){photo(s,path.join(V,name),x,y,w,h);}
function cap(s,txt,x,y,w){t(s,txt,x,y,w,.34,11,{color:C.muted});}
function base(section,title) {
  const s=p.addSlide();n++;s.background={color:C.bg};
  // H1 = phần chính. Tất cả tiêu đề phụ và nội dung đều nhỏ hơn 32 pt.
  t(s,section.toUpperCase(),.55,.35,12.25,.61,32,{bold:true,color:C.accent});
  line(s,.55,1.12,1.17,1.12,C.yellow,3.5);
  if(title.length>85)t(s,title,.55,1.25,12.2,.75,20,{bold:true,valign:'top'});
  else t(s,title,.55,1.36,12.2,.45,23,{bold:true});
  line(s,.55,6.99,12.78,6.99);
  photo(s,LOGO,.55,7.09,1.05,.29);
  t(s,'RESEARCH & ENGINEERING REVIEW',1.85,7.12,7,.2,8.5,{color:C.muted});
  t(s,String(n).padStart(2,'0'),12.2,7.07,.58,.3,11,{bold:true,color:C.accent,align:'right'});
  return s;
}
function source(s,txt,url) {
  t(s,txt,.55,6.69,12.2,.22,9.5,{color:C.muted,...(url?{hyperlink:{url}}:{})});
}
function note(s,seconds,body,refs='') {
  s.addNotes(`Thời lượng gợi ý: ${seconds} giây.\n\n${body}\n\nNguồn và bằng chứng: ${refs}`);
  slideIndex.push({slide:n,seconds,body,refs});
}
function part(section,title,step,total=6) {
  const s=base(section,title);
  t(s,`${String(step).padStart(2,'0')} / ${String(total).padStart(2,'0')}`,11.8,.51,.98,.25,11,{color:C.muted,align:'right'});
  return s;
}
function history(s,txt='Kết quả cũ còn dùng ảnh test làm đầu vào NuRec, nên cần chạy lại để đánh giá công bằng.') {
  t(s,txt,.55,6.21,12.2,.3,13,{bold:true,color:C.stop});
}
function plot(s,name,x,y,w,h) {photo(s,path.join(V,'plots',name+'.png'),x,y,w,h);}
function takeaway(s,txt,y=6.18){t(s,txt,.55,y,12.2,.35,18,{bold:true,color:C.accent});}
function heading(s,txt,x,y,w,size=19){t(s,txt,x,y,w,.36,size,{bold:true,color:C.accent});}
// Bảng kiểu booktabs (LaTeX): \toprule và \bottomrule đậm, \midrule mảnh dưới tiêu đề,
// không kẻ dọc, không kẻ giữa các hàng; cột số căn phải. opts.sep: chỉ số hàng thân (0-based)
// mà phía trên có \cmidrule mảnh để tách nhóm; opts.boldRows: các hàng in đậm. Trả về y của \bottomrule.
const NUM=/^[\s\d.,–\-−→×/+*%†]+(\s?(dB|s|ph|phút|m|M|GiB|MiB|FPS|°))?[*†]?$/;
function gridTable(s,head,rows,x,y,widths,rowH=.62,size=16,opts={}) {
  const W=widths.reduce((a,b)=>a+b,0), hh=Math.min(rowH,.46);
  const align=widths.map((_,j)=>opts.align?.[j]||(j>0&&rows.every(r=>NUM.test(String(r[j]))||r[j]==='—')?'right':'left'));
  // In đậm số thắng: opts.best[j] = 'max' | 'min' cho từng cột; so trong từng nhóm hàng opts.bestIn
  // (mặc định cả bảng; nhóm một hàng thì không có thắng). opts.win: hàng có tên method/approach thắng.
  const bold=new Set();
  const val=v=>{const m=String(v).match(/\d+(?:,\d+)?/g);return m?m.map(z=>+z.replace(',','.')).reduce((a,b)=>a+b,0)/m.length:NaN;};
  (opts.bestIn||[rows.map((_,i)=>i)]).forEach(g=>{if(g.length<2)return;(opts.best||[]).forEach((dir,j)=>{
    if(!dir)return;const vs=g.map(i=>[i,val(rows[i][j])]).filter(r=>!isNaN(r[1]));if(vs.length<2)return;
    const b=dir==='max'?Math.max(...vs.map(r=>r[1])):Math.min(...vs.map(r=>r[1]));
    vs.forEach(r=>{if(r[1]===b)bold.add(r[0]+','+j);});});});
  (opts.boldCells||[]).forEach(([i,j])=>bold.add(i+','+j));
  const names=opts.nameCols??2;
  [...(opts.win||[]),...(opts.boldRows||[])].forEach(i=>{for(let j=0;j<names;j++)bold.add(i+','+j);});
  const cell=(row,yy,h,i)=>{let xx=x;row.forEach((v,j)=>{
    t(s,String(v),xx+.06,yy+.03,widths[j]-.14,h-.06,size,{bold:i<0||bold.has(i+','+j),align:align[j]});xx+=widths[j];});};
  line(s,x,y,x+W,y,C.ink,1.5);
  cell(head,y,hh,-1);
  let yy=y+hh;line(s,x,yy,x+W,yy,C.ink,.75);
  rows.forEach((row,i)=>{if(opts.sep?.includes(i))line(s,x+.06,yy,x+W-.06,yy,C.faint,.5);cell(row,yy,rowH,i);yy+=rowH;});
  line(s,x,yy,x+W,yy,C.ink,1.5);
  return yy;
}
// Ba nhóm Ưu điểm / Nhược điểm / Ứng dụng xếp dọc trong một cột hẹp.
function assessStack(s,x,y,w,pros,cons,uses,size=14) {
  [['Ưu điểm',pros],['Nhược điểm',cons],['Trường hợp sử dụng',uses]].forEach((g,i)=>{
    const yy=y+i*1.3;heading(s,g[0],x,yy,w,17);
    g[1].forEach((v,j)=>t(s,'•  '+v,x,yy+.4+j*.4,w,.38,size));
  });
}
function plain(s,rows,x,y,w,step=.7,size=18){rows.forEach((v,i)=>t(s,v,x,y+i*step,w,step-.12,size));}

function assessmentColumns(s,pros,cons,useCases) {
  [['Ưu điểm',pros],['Nhược điểm',cons],['Trường hợp sử dụng',useCases]].forEach((r,i)=>{
    const x=.55+i*4.18;
    heading(s,r[0],x,2.34,3.85,21);
    r[1].forEach((txt,j)=>t(s,txt,x,3.15+j*1.18,3.85,.98,20,{valign:'top'}));
  });
}

// Kết luận chung của một approach: ba cột Ưu điểm / Nhược điểm / Trường hợp sử dụng, rồi một câu kết luận.
function conclude(s,pros,cons,uses,verdict) {
  [['Ưu điểm',pros],['Nhược điểm',cons],['Trường hợp sử dụng',uses]].forEach((g,i)=>{
    const x=.55+i*4.18;heading(s,g[0],x,2.05,3.85,21);
    g[1].forEach((v,j)=>t(s,'•  '+v,x,2.6+j*.85,3.85,.78,16,{valign:'top'}));
  });
  line(s,.55,5.2,12.78,5.2);
  heading(s,'Kết luận',.55,5.35,12.23,19);
  t(s,verdict,.55,5.75,12.23,.5,17,{bold:true,color:C.accent});
}
const BD=path.join(__dirname,'../../weekly-report/draft/week04/benchmark_week04');
// Video kết quả đặt vừa khung theo tỷ lệ ảnh bìa. Video và ảnh bìa trong figures/review/video/ được mã hóa lại
// từ benchmark_week04 bằng ffmpeg: H.264 High level 4.1, tối đa 1920×1080, 25 fps, faststart (bản gốc 2–6 fps,
// có file vượt giới hạn khung hình của level 4.1 nên PowerPoint không phát được).
function video(s,run,x,y,w,h){
  const cover=path.join(V,'video',run+'.png'),d=imageSize(fs.readFileSync(cover)),k=Math.min(w/d.width,h/d.height);
  const fw=d.width*k,fh=d.height*k;
  s.addMedia({type:'video',path:path.join(V,'video',run+'.mp4'),x:x+(w-fw)/2,y:y+(h-fh)/2,w:fw,h:fh,
    cover:'data:image/png;base64,'+fs.readFileSync(cover).toString('base64')});
}
function bench(s,rel,x,y,w,h){photo(s,path.join(BD,rel),x,y,w,h);}

async function main(){
  const original=fs.readFileSync(OUT), old=await JSZip.loadAsync(original);
  const W3='docs/weekly-report/tuan-03_2026-11-21.md';
  const W4='docs/weekly-report/tuan-04_2026-11-28.md';
  const BW='docs/weekly-report/draft/week04/benchmark_week04';
  const ARCH='docs/drive2sim/ARCHITECTURE.md';
  const A='I · Per-scene Optimization', B='II · Feed-forward Reconstruction';
  const H='III · Hybrid Reconstruction', D='IV · Online Incremental / SLAM', K='V · Tích hợp CARLA';

  // 01 · Bìa (XML bìa được chép lại từ file cũ ở cuối main)
  {
    const s=p.addSlide();n++;s.background={color:'000000'};
    note(s,15,'Giới thiệu nhóm và đề tài. Báo cáo đi qua bốn hướng tái dựng, mỗi hướng gồm method, pipeline, đầu vào cảm biến, kết quả và kết luận; sau đó là phần tích hợp CARLA.');
  }

  // 02 · Mục lục
  {
    const s=base('Mục lục','Bốn hướng tái dựng → Tích hợp CARLA → So sánh và kết luận');
    heading(s,'Các hướng tiếp cận',.55,2.15,5.85,20);
    heading(s,'Mô phỏng và tổng hợp',6.95,2.15,5.83,20);
    const left=[['Bốn hướng và các method','03',3],['Renderer và loại camera','04',4],
      ['I · Per-scene Optimization','05–11',5],['II · Feed-forward Reconstruction','12–15',12],
      ['III · Hybrid Reconstruction','16–19',16],['IV · Online Incremental / SLAM','20–24',20]];
    const right=[['V · Tích hợp CARLA','25–26',25],['So sánh bốn hướng','27',27],['Bảng tổng hợp benchmark','28',28],['Kết luận và đề xuất','29',29],['Q&A','30',30]];
    const entry=(r,x,y,w)=>{
      t(s,r[0],x,y,w-1,.34,17,{hyperlink:{slide:r[2]}});
      t(s,r[1],x+w-.9,y,.9,.34,15,{align:'right',color:C.muted});
    };
    left.forEach((r,i)=>entry(r,.55,2.7+i*.45,5.85));
    right.forEach((r,i)=>entry(r,6.95,2.7+i*.45,5.83));
    heading(s,'Mỗi hướng tiếp cận gồm',.55,5.55,5.85,19);
    t(s,'Ý tưởng và các method → Pipeline và đầu vào cảm biến\n→ Kết quả và metric → Ưu, nhược điểm, ứng dụng, kết luận',.55,5.95,5.85,.65,14);
    source(s,'Bấm vào tên mục để chuyển đến phần tương ứng.');
    note(s,20,'Mỗi hướng có cùng bốn câu hỏi: là gì và gồm method nào; chạy ra sao, cần camera nào, có dùng LiDAR không; kết quả đo được; nên dùng khi nào. CARLA được tách thành phần riêng để so mức khả thi giữa các hướng. Q&A nằm ngoài 30 phút.');
  }

  // 03 · Bốn hướng và các method
  {
    const s=base('Bốn hướng tiếp cận và các method','Mỗi hướng gồm nhiều method; cột cuối ghi method nhóm đã chạy');
    gridTable(s,['Hướng','Ý tưởng','Các method trong hướng','Nhóm đã chạy'],[
      ['Per-scene','Train một mô hình riêng cho từng cảnh, sao cho ảnh dựng ra giống ảnh camera thật.','Tĩnh: 3DGS · Theo thời gian: PVG, DeformableGS, BézierGS · Đồ thị cảnh: Street GS, OmniRe','Cả năm method; tăng tốc bằng FastGS, Faster-GS'],
      ['Feed-forward','Mạng đã học sẵn từ nhiều cảnh; gặp cảnh mới chỉ chạy một lần, không phải train.','pixelSplat · MVSplat · Instant NuRec','Instant NuRec'],
      ['Hybrid','Instant NuRec dựng nhanh cảnh, rồi train thêm vài phút để ảnh giống thật hơn.','Instant NuRec → tối ưu tiếp · có thể thêm Fixer','Instant NuRec → tối ưu tiếp'],
      ['Online / SLAM','Vừa tự tính vị trí camera, vừa vẽ dần bản đồ 3D khi xe chạy.','MonoGS · SplaTAM · MCGS-SLAM','MCGS-SLAM']
    ],.55,2.05,[1.9,3.3,4.0,3.03],.95,15);
    source(s,'Phân loại theo cách dựng cảnh; một method có thể vừa theo thời gian vừa là đồ thị cảnh.');
    note(s,60,'Bốn hướng là bốn thiết kế thực nghiệm. Per-scene tối ưu từ đầu cho mỗi cảnh. Feed-forward dùng mạng đã huấn luyện, dự đoán một lần. Hybrid nối hai bước: PLY của Instant NuRec là điểm xuất phát, sau đó stage train.nurec_refine tối ưu tiếp các Gaussian theo ảnh train của cảnh. Online / SLAM tự ước lượng pose. pixelSplat, MVSplat, MonoGS, SplaTAM chỉ là tham khảo thiết kế, không chạy.','https://pixelsplat.github.io/; https://donydchen.github.io/mvsplat/; '+U.nurec+'; '+U.mcgs+'; docs/methods/nurec.md');
  }

  // 04 · Renderer (bản cũ)
  {
    const s=base('Renderer & Cấu hình cảm biến','Ba renderer biến cùng một cảnh Gaussian thành ảnh theo những cách khác nhau');
    const cols=[
      ['3DGS','3dgs_overview.jpg','Chiếu Gaussian lên mặt ảnh bằng xấp xỉ tuyến tính.','Dùng làm cấu hình mốc cho camera pinhole.'],
      ['3DGUT','3dgut_teaser.jpg','Chiếu các điểm mẫu của Gaussian qua mô hình camera phi tuyến.','Nhận cả pinhole và fisheye trong tool.'],
      ['3DGEER','3dgeer_integral.jpg','Tính tích phân Gaussian dọc theo tia đi qua từng pixel.','Nhận cả pinhole và fisheye trong tool.']
    ];
    cols.forEach((r,i)=>{const x=.55+i*4.18;heading(s,r[0],x,2.18,3.85,23);fig(s,r[1],x,2.87,3.85,1.54);t(s,r[2],x,4.69,3.85,.78,18);t(s,r[3],x,5.62,3.85,.58,17,{color:C.accent,bold:true});});
    source(s,'Hình và cơ chế lấy từ paper gốc 3DGS, 3DGUT và 3DGEER; khả năng tích hợp đối chiếu code hiện tại.');
    note(s,60,'Renderer là bộ dựng ảnh: nhận cảnh Gaussian, mô hình camera, vị trí/hướng camera và thời điểm để tính ảnh. Nó khác method tái dựng như OmniRe hoặc PVG. 3DGS gốc dùng xấp xỉ tuyến tính của phép chiếu nên chỉ hợp pinhole. 3DGUT dùng Unscented Transform, đưa sigma points qua phép chiếu phi tuyến. 3DGEER dùng tích phân ray–Gaussian chính xác. Tool giới hạn góc lệch trục 88° cho fisheye ở cả 3DGUT và 3DGEER. Ba hình không phải kết quả benchmark Drive2Sim.','https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/; https://research.nvidia.com/labs/toronto-ai/3DGUT/; https://zixunh.github.io/3d-geer/; drive2sim/stages/train/drivestudio.py');
  }

  // 05 · Per-scene: ý tưởng + method
  {
    const s=part(A,'Mỗi cảnh train một mô hình riêng: hàng triệu Gaussian (đốm 3D có vị trí, kích thước, màu) được train để ảnh dựng ra giống ảnh camera thật của chính cảnh đó.',1,7);
    const types=[['Biểu diễn cảnh tĩnh','3DGS gốc: cảnh đứng yên, các Gaussian không đổi theo thời gian.'],
      ['Biểu diễn theo thời gian','PVG · DeformableGS · BézierGS: Gaussian được phép di chuyển hoặc biến dạng theo thời gian.'],
      ['Scene graph: đồ thị cảnh','Street GS · OmniRe: tách nền, từng xe, từng người thành phần riêng, mỗi phần có quỹ đạo riêng.']];
    types.forEach((r,i)=>{const y=2.25+i*1.15;heading(s,r[0],.55,y,4.6,17);t(s,r[1],.55,y+.38,4.6,.62,14,{valign:'top'});});
    visual(s,'omnire-official.png',5.45,2.2,7.33,3.7);
    takeaway(s,'Tăng tốc dùng chung cho các method: FastGS và Faster-GS giảm số Gaussian và thời gian train.',6.12);
    source(s,'Hình thuật toán từ OmniRe, ICLR 2025.',U.omnire);
    note(s,60,'Per-scene là cách học: với mỗi scene, tối ưu một bộ tham số để ảnh render khớp observations. Static và temporal nói về phụ thuộc thời gian; scene graph nói về cách tổ chức scene, nên đây không phải ba nhóm loại trừ nhau. OmniRe có nút nền, trời, xe cứng, người (SMPL) và vật biến dạng. Không mặc định OmniRe tốt nhất mọi scene; kết quả ở các trang sau.',U.gs+'; https://logosintelligencelab.github.io/PVG/; '+U.omnire+'; drive2sim/approaches/');
  }

  // 06 · Per-scene: pipeline + đầu vào cảm biến
  {
    const s=part(A,'Pipeline và đầu vào cảm biến của từng method',2,7);
    heading(s,'Pipeline trong Drive2Sim',.55,2.02,12.23,18);
    [['Chuẩn bị','Mask trời, thân xe; SMPL người (OmniRe)'],['Khởi tạo','Gaussian từ điểm LiDAR'],['Huấn luyện','30.000 bước; loss ảnh + độ sâu LiDAR'],['Đánh giá','PSNR, SSIM, LPIPS ở khung test'],['Xuất','Checkpoint, PLY, video']].forEach((r,i)=>{
      const x=.55+i*2.45;t(s,`${i+1}  ${r[0]}`,x,2.42,2.35,.32,15,{bold:true,color:C.accent});t(s,r[1],x,2.76,2.35,.55,13,{valign:'top'});});
    gridTable(s,['Method','Loại camera','Số camera đã chạy','LiDAR dùng ở giai đoạn','Hộp bao 3D'],[
      ['OmniRe','Pinhole · fisheye · kết hợp','3 / 5 pinhole; 2 / 4 fisheye; 2 pinhole + 2 fisheye','Bắt buộc: khởi tạo, loss độ sâu','Cần; SMPL cho người'],
      ['Street GS','Pinhole · kết hợp','3 pinhole; thử 2 pinhole + 2 fisheye','Bắt buộc: khởi tạo, loss độ sâu','Cần'],
      ['BézierGS','Pinhole · fisheye*','3 pinhole','Bắt buộc: khởi tạo, loss độ sâu','Cần'],
      ['PVG','Pinhole · fisheye*','5 pinhole; 2 pinhole + 2 fisheye','Tùy chọn khi train; vẫn cần khi nạp, đánh giá','Không cần'],
      ['DeformableGS','Pinhole · fisheye*','5 pinhole','Tùy chọn khi train; vẫn cần khi nạp, đánh giá','Không cần']
    ],.55,3.45,[1.7,2.3,3.3,3.3,1.63],.5,13);
    source(s,'* Fisheye cần renderer 3DGUT hoặc 3DGEER; BézierGS, DeformableGS mới khai báo, chưa chạy fisheye. Nguồn: approach YAML, tuần 03–04, benchmark tuần 04.');
    note(s,70,'Per-scene dùng camera đã có pose. Số camera chạy được do split quyết định, không phải giới hạn cố định của method. OmniRe: nuScenes 3 pinhole, Waymo 5 pinhole, KITTI-360 2 fisheye, 2 pinhole + 2 fisheye, PHENIKAA 4 fisheye. PVG có run 2 pinhole + 2 fisheye với 3DGEER nhưng kết quả bất thường. LiDAR: OmniRe, Street GS, BézierGS dùng điểm LiDAR để khởi tạo Gaussian và loss độ sâu; pipeline không cho tắt. PVG, DeformableGS có cờ lidar=false bỏ khởi tạo và loss độ sâu, nhưng scene vẫn phải có LiDAR để nạp và đo AbsRel. LiDAR còn là ground truth độ sâu khi đánh giá.','drive2sim/approaches/{omnire,streetgs,pvg,deformablegs,beziergs}.yaml; drive2sim/stages/train/drivestudio.py:LIDAR_FREE_METHODS; tests/drive2sim/engine/test_resolve.py; '+W3+' §5.1–5.2; '+W4+' §5.1, §5.6; '+BW+'/README.md');
  }

  // 07 · Per-scene: kết quả Waymo cao tốc
  {
    const s=part(A,'Kết quả trên cảnh cao tốc Waymo: OmniRe + FastGS cao nhất cả toàn ảnh (PSNR) và vùng xe',3,7);
    gridTable(s,['Method','Đầu vào','PSNR','SSIM','LPIPS','PSNR xe','AbsRel','Train (phút)','VRAM train','FPS render'],[
      ['OmniRe + FastGS','LiDAR + hộp bao','25,92','0,799','0,381','23,75','0,042','18,7','2,8','69,2'],
      ['PVG','LiDAR','24,01','0,755','0,470','15,01','3,05','29,0','5,9','81,6'],
      ['DeformableGS','LiDAR','24,04','0,764','0,442','14,97','0,19','81,8','21,6','27,9'],
      ['PVG','Không LiDAR','25,02','0,767','0,402','18,10','18,1','27,0','5,4','94,5']
    ],.55,2.02,[2.05,1.55,.95,.95,.95,1.05,1.0,1.2,1.33,1.2],.38,13,{best:[0,0,'max','max','min','max','min','min','min','max'],win:[0],nameCols:1});
    bench(s,'01_W1_A-LB_OmniRe-FastGS/render/gt_render_error.jpg',.55,4.05,6.3,2.2);
    plain(s,['OmniRe hơn PVG 1,9 dB tổng và 8,7 dB vùng xe nhờ dựng riêng từng xe.','PVG và DeformableGS ngang nhau; DeformableGS train lâu gấp 2,8 lần, VRAM gấp 3,6 lần.','Bỏ LiDAR: PVG tăng 1,0 dB ảnh nhưng độ sâu sai (AbsRel 18,1).','FastGS (nuScenes): Gaussian 1,52 M → 0,55 M, train giảm khoảng 24%.'],7.1,4.05,5.68,.55,13.5);
    cap(s,'VRAM train: đỉnh GiB lúc train. FPS render: model vẽ ảnh test ở 960×443 sau khi train, chưa phải realtime. AbsRel: sai số độ sâu so với LiDAR.',.55,6.3,12.23);
    source(s,'benchmark_week04 #1–#4: Waymo segment 83, 198 khung, 575 m, 5 pinhole; RTX 4090; 30.000 bước; một seed. FastGS: tuần 03 §5.1.');
    note(s,70,'Cùng cảnh, cùng split every8_5cams, cùng GPU nên so được với nhau; mỗi cấu hình một seed nên chênh dưới 0,3 dB coi là ngang. Train là vòng tối ưu, chưa gồm chuẩn bị và đánh giá. VRAM là đỉnh cấp phát của tiến trình train, đổi từ MiB sang GiB (MiB/1024); README benchmark ghi GB theo MiB/1000. PVG không LiDAR cao hơn bản có LiDAR 1,0 dB ở cảnh này nhưng ngược lại ở cảnh Waymo đô thị; cần lặp seed trước khi kết luận.',BW+'/0{1,2,3,4}_*/metrics_summary.json; '+BW+'/README.md §1, §4; '+W3+' §5.1');
  }

  // 08 · Per-scene: vật thể động
  {
    const s=part(A,'Vật thể động: chỉ OmniRe + SMPL dựng được người đang đi',4,7);
    heading(s,'Waymo đô thị · khoảng 27 người đi bộ',.55,2.02,6.7,17);
    gridTable(s,['Method','PSNR','LPIPS','PSNR người','PSNR xe'],[['OmniRe + SMPL','33,37','0,056','23,59','29,60'],['PVG','29,79','0,126','24,21','24,01'],['DeformableGS','26,94','0,119','20,14','21,72'],['PVG không LiDAR','29,02','0,131','23,20','23,74']],.55,2.42,[2.4,.95,.95,1.3,1.1],.38,13,{best:[0,'max','min','max','max'],win:[0],nameCols:1});
    bench(s,'21_W1old_A-LB_OmniRe-SMPL/render/gt_render_error.jpg',.55,4.45,6.7,1.8);
    heading(s,'Waymo 017 · T4 · BézierGS và Street GS',7.55,2.02,5.23,17);
    gridTable(s,['Method','PSNR','Gaussian','Train (phút)'],[['BézierGS / tool','27,76','4,35 M','295'],['BézierGS + FastGS','27,69','0,57 M','162'],['Street GS + FastGS','27,37','0,74 M','113'],['BézierGS mã gốc','29,91','1,87 M','169,5']],7.55,2.42,[2.15,.9,1.05,1.13],.38,13,{best:[0,'max','min','min'],bestIn:[[0,1,2]],win:[0],nameCols:1});
    plain(s,['BézierGS dựng vùng động tốt hơn Street GS khoảng 1,5 dB.','Street GS train nhanh nhất nhưng không có SMPL cho người.','Bản tool của BézierGS còn kém mã gốc 2,2 dB.'],7.55,4.5,5.23,.5,13.5);
    cap(s,'Ảnh OmniRe + SMPL: người đang đi được dựng rõ. PVG cho bóng mờ, DeformableGS xóa mất người, nhưng PSNR vùng người không phản ánh điều này.',.55,6.3,12.23);
    source(s,'Waymo đô thị: benchmark_week04 #1–#4 cũ (segment 23, 150 khung, 5 pinhole). Waymo 017: tuần 04 §5.6.');
    note(s,65,'Cảnh cao tốc không có người nên phần người được đo trên cảnh Waymo đô thị. OmniRe dựng 186.030 Gaussian SMPL, tương đương khoảng 27 người. PVG có PSNR người cao nhất vì PSNR thưởng ảnh mờ hơn ảnh sắc mà lệch vài pixel; cần thêm LPIPS theo vùng người. Ba run đầu chạy song song nên thời gian train không so được. Waymo 017 là đợt chạy khác, GPU T4; không so chéo với bảng trái.',BW+'/README.md §5; '+BW+'/2{1,2,3,4}_*/metrics_summary.json; '+W4+' §5.6');
  }

  // 09 · Per-scene: fisheye và cảnh dài
  {
    const s=part(A,'Camera fisheye và cảnh dài trên KITTI-360',5,7);
    gridTable(s,['Thử nghiệm','Method · renderer','Camera','PSNR','SSIM','LPIPS','Ghi chú'],[
      ['Fisheye, 200 khung','OmniRe · 3DGUT','2 pinhole + 2 fisheye','23,17','0,792','0,191','pinhole 25,04 · fisheye 22,24'],
      ['Fisheye, 200 khung','OmniRe · 3DGEER','2 pinhole + 2 fisheye','22,61','0,793','0,165','pinhole 25,37 · fisheye 21,23'],
      ['Fisheye, 200 khung','PVG · 3DGEER','2 pinhole + 2 fisheye','19,24','0,703','0,303','bất thường, chưa dùng được'],
      ['Có người, 220 khung','OmniRe · 3DGEER','2 pinhole','27,45','0,852','0,126','vùng người 24,60'],
      ['Cảnh dài 1,29 km','OmniRe · 3DGEER','2 pinhole','20,74','0,651','0,417','xe tĩnh mất hết Gaussian'],
      ['320 khung đầu','một khối / hai chunk','2 pinhole','25,03 / 25,74','0,804 / 0,829','0,199 / 0,127','chunk train lâu gấp 1,8 lần']
    ],.55,2.02,[1.95,1.9,2.0,1.2,1.2,1.2,2.78],.38,12.5,{sep:[3],best:[0,0,0,'max','max','min',0],bestIn:[[0,1,2]],win:[0]});
    bench(s,'11_B2_OmniRe-long-864/render/gt_render_error.jpg',.55,4.82,4.2,1.45);
    plain(s,['Fisheye: 3DGUT và 3DGEER ngang nhau; 3DGEER tốt hơn trên pinhole, kém 1,0 dB trên fisheye.','Cảnh dài: VRAM chỉ 2,7 GiB nhưng ảnh mờ vì 30.000 bước chia cho 1728 ảnh.','FastGS xóa hết Gaussian xe tĩnh vì ngưỡng xóa bằng đúng độ mờ khởi tạo (0,1).'],4.95,4.82,7.83,.45,13.5);
    cap(s,'Ảnh: một khung test cảnh dài; xe đỗ bên trái có trong ảnh thật nhưng mất trong ảnh dựng.',.55,6.3,12.23);
    source(s,'benchmark_week04 #5–#7, #10, #11, #15, #16: KITTI-360 0003; RTX 4090; 30.000 bước; một seed.');
    note(s,65,'Ba dòng đầu cùng đoạn 200 khung có 2 pinhole + 2 fisheye để so renderer cho fisheye. Nhóm chốt 3DGEER cho các run sau vì A3 và cảnh dài chỉ có pinhole. PVG + 3DGEER có PSNR lúc train chỉ 8–9 dB, có lỗi chưa tìm ra. Cảnh dài chạy một run được nhưng chất lượng thấp. Chia hai chunk tốt hơn một khối 0,7 dB, nhưng mỗi ảnh được nhiều bước hơn 1,8 lần nên chưa tách được lợi ích của việc chia.',BW+'/README.md §6–8; '+BW+'/{05,06,07,10,11,15,16}_*/metrics_summary.json');
  }

  // 10 · Per-scene: kết luận
  {
    const s=part(A,'Kết luận: ưu, nhược điểm và trường hợp sử dụng của từng method',6,7);
    gridTable(s,['Method','Ưu điểm','Nhược điểm','Trường hợp sử dụng'],[
      ['OmniRe','Dựng riêng nền, xe, người (SMPL); tốt nhất trên Waymo.','Cần hộp bao 3D; mất xe tĩnh ở cảnh dài.','Cảnh có xe, người và đủ nhãn.'],
      ['Street GS','Train nhanh; có mô hình xe riêng.','Không dựng người (không có SMPL).','Ưu tiên xe, cần train nhanh.'],
      ['BézierGS','Vùng động tốt hơn Street GS.','Train lâu; bản tool kém mã gốc.','Khảo sát quỹ đạo vật thể.'],
      ['PVG','Không cần hộp bao; FPS cao.','Xe và người bị nhòe.','Dữ liệu thiếu nhãn hộp bao.'],
      ['DeformableGS','Không cần hộp bao; độ sâu tốt hơn PVG.','VRAM 21,6 GiB; xóa người đang đi.','GPU lớn, khảo sát biến dạng.']
    ],.55,2.02,[1.85,3.6,3.4,3.38],.66,14);
    t(s,'Chọn OmniRe + FastGS khi có hộp bao 3D, PVG khi thiếu nhãn. Cảnh dài cần sửa ngưỡng xóa Gaussian xe của FastGS.',.55,5.95,12.23,.55,17,{bold:true,color:C.accent});
    source(s,'Tổng hợp từ benchmark tuần 04 và báo cáo tuần 03–04; đề xuất chỉ áp dụng trong điều kiện dữ liệu đã đo.');
    note(s,75,'Use case là đề xuất có điều kiện, không phải nghiệm thu production. OmniRe phụ thuộc nhãn và cần sửa pruning RigidNodes cho cảnh dài. PVG giảm phụ thuộc hộp bao nhưng vật thể động nhòe. DeformableGS chưa chứng minh lợi ích ảnh hơn PVG. Khả năng CARLA của từng method trình bày ở phần V.',BW+'/README.md §1, §10; '+W3+' §5.1; '+W4+' §5.6');
  }

  // Per-scene: video kết quả
  {
    const s=part(A,'Video kết quả: ảnh thật (trên) và ảnh dựng (dưới) ở các khung test',7,7);
    heading(s,'OmniRe + FastGS · Waymo cao tốc · 5 pinhole',.55,2.0,7.0,16);
    video(s,'01_W1_A-LB_OmniRe-FastGS',.55,2.35,7.0,1.87);
    heading(s,'OmniRe + SMPL · Waymo đô thị · 5 pinhole',.55,4.3,7.0,16);
    video(s,'21_W1old_A-LB_OmniRe-SMPL',.55,4.65,7.0,1.87);
    heading(s,'OmniRe · 3DGEER · KITTI-360 fisheye',7.9,2.0,4.88,16);
    video(s,'06_A2_A-LB_OmniRe-3DGEER',7.9,2.35,4.88,4.17);
    note(s,60,'Ba video lấy từ benchmark tuần 04, mỗi video chạy mọi khung test ở 2 khung/giây; GT ở trên, render ở dưới. Waymo cao tốc: xe đang chạy được dựng rõ. Waymo đô thị: người đi bộ được dựng bằng SMPL. KITTI-360: hai camera pinhole ở trên, hai camera fisheye ở dưới. Video chỉ phát khi trình chiếu .pptx; bản PDF hiện khung đầu.',BW+'/{01,21,06}_*/render/compare_gt_vs_render.mp4');
  }

  // 11 · Feed-forward: ý tưởng + method
  {
    const s=part(B,'Mạng đã học sẵn từ rất nhiều cảnh. Gặp cảnh mới, nó nhìn ảnh camera và dựng ngay cảnh 3D bằng cách dự đoán Gaussian trong vài giây, không phải train.',1,4);
    gridTable(s,['Method','Cách tái dựng cảnh','Vai trò'],[
      ['pixelSplat','Độ sâu từ hai ảnh → Gaussian.','Tham khảo'],
      ['MVSplat','So khớp nhiều góc nhìn.','Tham khảo'],
      ['Instant NuRec','Dữ liệu nhiều camera trên xe.','Thực nghiệm']
    ],.55,2.25,[1.8,2.9,1.2],.6,14);
    fig(s,'instantnurec_method.jpg',6.75,2.2,6.03,3.6);
    takeaway(s,'Feed-forward chạy Instant NuRec một lần, không tối ưu thêm (refine_iters = 0).',6.12);
    source(s,'pixelSplat (CVPR 2024), MVSplat (ECCV 2024). Hình thuật toán: NVIDIA Instant NuRec.',U.nurec);
    note(s,60,'Feed-forward học một ánh xạ từ ảnh sang Gaussian từ trước, rồi dự đoán scene mới mà không tối ưu theo từng scene. Chọn Instant NuRec vì đầu vào là driving log nhiều camera và định dạng NCore. Paper có dynamics, sky và collision geometry; bản export của tool hiện chỉ có PLY tĩnh và phần trời riêng.','https://pixelsplat.github.io/; https://donydchen.github.io/mvsplat/; '+U.nurec+'; docs/methods/nurec.md');
  }

  // 12 · Feed-forward: pipeline + đầu vào cảm biến
  {
    const s=part(B,'Pipeline và đầu vào cảm biến của Instant NuRec',2,4);
    heading(s,'Pipeline',.55,2.02,5.9,18);
    plain(s,['01  Chuyển dữ liệu KITTI-360 sang định dạng NCore.','02  Chọn camera ngữ cảnh theo cấu hình.','03  Mạng suy luận Gaussian một lần.','04  Xuất PLY tĩnh và phần trời riêng.','05  Dựng ảnh ở khung test và chấm điểm.'],.55,2.45,5.9,.48,15);
    photo(s,path.join(R,'ncore-lidar-fisheye.jpg'),.55,4.95,5.9,1.25);
    heading(s,'Đầu vào cảm biến',6.9,2.02,5.88,18);
    gridTable(s,['Cấu hình','Camera dùng để suy luận'],[['pa-front','1 pinhole phía trước'],['pa-multiview','1 pinhole + 2 fisheye (đổi sang F-theta 120°)'],['Chỉ fisheye','Không chạy: thiếu camera trước pinhole']],6.9,2.42,[1.7,4.18],.5,13.5);
    heading(s,'LiDAR',6.9,4.55,5.88,18);
    t(s,'Mạng chỉ dùng ảnh RGB. LiDAR (nếu có) nằm trong clip NCore, dùng khi chuyển dữ liệu và kiểm calibration. Nhánh không LiDAR có trong converter nhưng chưa nghiệm thu.',6.9,4.95,5.88,1.2,14,{valign:'top'});
    source(s,'Quy tắc chọn camera: drive2sim/stages/train/nurec.py (context_cameras), prep/ncore.py. Ảnh: kiểm LiDAR trên fisheye, tuần 03.');
    note(s,60,'pa-multiview gốc nhận 1, 3 hoặc 5 camera, nhưng wrapper KITTI hiện trả bộ ba image_00, image_02, image_03 nếu đủ, còn lại chỉ image_00. Hai ảnh fisheye được đổi sang F-theta 120 độ ở chế độ rectify120. Split chỉ có fisheye bị từ chối vì thiếu image_00. Ngoài ảnh, NuRec cần pose camera và calibration.','drive2sim/stages/train/nurec.py:context_cameras; drive2sim/stages/prep/ncore.py; drive2sim/external/nurec/__init__.py:SENSORS; docs/methods/nurec.md');
  }

  // 13 · Feed-forward: kết quả
  {
    const s=part(B,'Kết quả: dựng được cảnh nhưng thiếu nhiều vùng và vật thể động',3,4);
    gridTable(s,['Cảnh KITTI-360','Camera của cảnh','PSNR','Độ phủ ảnh'],[['0006 · 782 khung','2 pinhole + 2 fisheye','9,27','35–54%'],['0010 · 170 khung','2 pinhole + 2 fisheye','9,96','35–54%'],['0005 · 120 khung','2 pinhole','10,17','35–54%']],.55,2.02,[3.0,4.0,2.0,3.23],.4,14);
    plot(s,'nurec-initial',.55,3.75,6.2,2.4);
    photo(s,path.join(R,'nurec-kitti360-fisheye.jpg'),7.0,3.75,5.78,1.6);
    t(s,'Ảnh chưa ghép trời, mặt đường nhòe, PLY tĩnh thiếu xe đang chạy.',7.0,5.42,5.78,.5,13.5,{valign:'top'});
    history(s);
    source(s,'PSNR và độ phủ: tuần 04 §5.4 (khoảng độ phủ chung cho ba cảnh). Ảnh: KITTI-360 0003, 40 khung, tuần 03 §5.5.');
    note(s,65,'Độ phủ ảnh là tỷ lệ vùng ảnh hợp lệ mà mô hình vẽ được; báo cáo chỉ ghi khoảng 35–54% cho cả ba cảnh. Cách chấm tính cả vùng trời và vùng xa bị bỏ trống nên điểm thấp hơn khoảng 16 dB của tuần 03. Các run còn ảnh đánh giá trong đầu vào NuRec. Thời gian suy luận 10–20,5 giây từng đo trên một cấu hình 0005 khác, không gán cho bảng này.',W4+' §5.4; '+W3+' §5.5; docs/methods/nurec.md');
  }

  // 14 · Feed-forward: kết luận
  {
    const s=part(B,'Kết luận: nhanh, nhưng chưa đủ chất lượng để dùng trực tiếp',4,4);
    conclude(s,['Tạo cảnh trong vài giây, không cần tối ưu.','Gaussian xuất ra làm điểm khởi đầu cho hybrid.'],['PSNR 9–10 dB; thiếu trời và xe đang chạy.','Run cũ còn ảnh test trong đầu vào; cần đo lại.'],['Xem nhanh, chọn cảnh trước khi tối ưu.','Khởi tạo cho hướng hybrid.'],'Instant NuRec hữu ích để khởi tạo nhanh, chưa đủ chất lượng để làm ảnh cảm biến.');
    source(s,'Nguồn: tuần 04 §5.4, docs/methods/nurec.md, kiểm tra ảnh đầu vào ngày 30/11.');
    note(s,55,'Ưu điểm chính là tốc độ. Chất lượng phụ thuộc loại cảnh và camera ngữ cảnh; số lịch sử chưa phải đánh giá trên ảnh chưa thấy. Use case hiện tại là khởi tạo và sàng lọc dữ liệu.',W4+' §5.4; docs/experiments/local/laptop_completion_20261130.md §3');
  }

  // 15 · Hybrid: ý tưởng + method
  {
    const s=part(H,'Instant NuRec dựng nhanh cảnh 3D, rồi train thêm cảnh đó vài phút trên ảnh camera thật để ảnh dựng giống thật hơn, không phải train từ đầu như per-scene.',1,4);
    visual(s,'instantnurec-refinement.png',.55,2.02,4.2,4.0);
    gridTable(s,['Method','Cách làm','Vai trò'],[
      ['Instant NuRec → tối ưu tiếp','Tối ưu vị trí, hướng, kích thước, độ mờ, màu của Gaussian bằng L1 + D-SSIM.','Thực nghiệm'],
      ['… + Fixer','Vá ảnh ở góc lệch làn bằng Fixer rồi tối ưu thêm.','Tùy chọn, chưa dùng']
    ],5.15,2.25,[2.6,3.7,1.33],.8,14);
    takeaway(s,'Hybrid so với feed-forward trên cùng cảnh: cùng điểm xuất phát, chỉ thêm bước tối ưu tiếp.',6.12);
    source(s,'Hình optional optimization: Instant NuRec. Bước tối ưu tiếp: stage train.nurec_refine (tools/ncore_refine.py).',U.nurec);
    note(s,60,'Hybrid gồm hai bước liên tiếp trên cùng một cảnh: Instant NuRec suy luận PLY, rồi stage train.nurec_refine tối ưu tiếp PLY đó. Bước tối ưu viết bằng thư viện gsplat, nhưng gsplat chỉ là công cụ, không phải method. Loss L1 + D-SSIM chỉ tính ở pixel ngoài mask thân xe mà Gaussian đã phủ; trời của NuRec nằm ngoài PLY. Fixer là vòng tùy chọn, mặc định tắt.',U.nurec+'; docs/methods/nurec.md; docs/methods/fixer.md; drive2sim/external/nurec/tools/ncore_refine.py');
  }

  // 16 · Hybrid: pipeline + đầu vào cảm biến
  {
    const s=part(H,'Pipeline và đầu vào cảm biến của hybrid',2,4);
    heading(s,'Pipeline',.55,2.02,5.9,18);
    plain(s,['01  Instant NuRec suy luận Gaussian ban đầu.','02  Tối ưu tiếp 30.000 bước theo ảnh huấn luyện.','03  Giữ nguyên số Gaussian; fisheye dựng bằng 3DGUT.','04  Xuất cảnh và chấm điểm ở khung test.'],.55,2.45,5.9,.5,15);
    heading(s,'Đầu vào cảm biến',6.9,2.02,5.88,18);
    gridTable(s,['Giai đoạn','Camera','LiDAR'],[['Instant NuRec','1 pinhole + 2 fisheye (pa-multiview)','Không dùng'],['Tối ưu tiếp','Mọi camera train của cảnh, pinhole và fisheye','Không dùng'],['Đánh giá','Khung test (mỗi khung thứ 8)','—']],6.9,2.42,[1.6,3.0,1.28],.6,13.5);
    t(s,'Cảnh đã chạy: 0005 có 2 pinhole; 0006 và 0010 có 2 pinhole + 2 fisheye. Loại camera là đặc điểm dữ liệu của từng cảnh, không phải một biến thể của hybrid.',.55,4.75,12.23,.75,15,{bold:true,color:C.accent,valign:'top'});
    source(s,'Cấu hình: tuần 04 §5.4; docs/methods/nurec.md; drive2sim/external/nurec/tools/ncore_refine.py.');
    note(s,60,'Bước tối ưu tiếp chỉ dùng ảnh và pose; không có loss LiDAR. Camera fisheye được dựng bằng 3DGUT như lúc chấm điểm. Ba cảnh KITTI-360 dùng chung một quy trình; khác nhau ở số khung và bộ camera có sẵn.',W4+' §5.4; docs/methods/nurec.md');
  }

  // 17 · Hybrid: kết quả
  {
    const s=part(H,'Kết quả: tối ưu tiếp tăng PSNR 4,2–5,9 dB so với Instant NuRec',3,4);
    gridTable(s,['Cảnh KITTI-360','Camera của cảnh','Instant NuRec','Sau tối ưu tiếp','SSIM','LPIPS','Tối ưu (s)'],[
      ['0006 · 782 khung','2 pinhole + 2 fisheye','9,27','13,46','0,502','0,694','422'],
      ['0010 · 170 khung','2 pinhole + 2 fisheye','9,96','15,14','0,573','0,577','161'],
      ['0005 · 120 khung','2 pinhole','10,17','16,04','0,503','0,523','126']
    ],.55,2.02,[1.9,2.6,1.5,1.75,1.3,1.3,1.88],.4,14,{boldCells:[[0,3],[1,3],[2,3]]});
    plot(s,'nurec-refinement',.55,3.72,6.6,2.4);
    plain(s,['Độ phủ ảnh tăng từ 35–54% lên 77–90%.','SSIM và LPIPS sau tối ưu vẫn còn thấp.','Thời gian chỉ tính bước tối ưu tiếp, trên RTX 6000 Ada.','Thử 153,6 M Gaussian, 50.000 bước: chỉ 11,74 dB, 7578 s.'],7.45,3.8,5.33,.55,14);
    history(s,'Số lịch sử: ảnh test còn trong đầu vào Instant NuRec; cần chạy lại trước khi so với per-scene.');
    source(s,'Nguồn: tuần 04 §5.4. PSNR, SSIM, LPIPS chấm trên vùng ảnh hợp lệ của khung test.');
    note(s,70,'Cột Instant NuRec chính là kết quả feed-forward ở phần II; cột sau tối ưu là hybrid. Cùng cảnh, cùng cách chấm nên phần tăng là do bước tối ưu tiếp. Thử 153,6 triệu Gaussian trên hai GPU đổi cả số điểm, số bước và cách chia cảnh nên chưa tách được nguyên nhân giảm chất lượng.',W4+' §5.4');
  }

  // 18 · Hybrid: kết luận
  {
    const s=part(H,'Kết luận: cải thiện rõ so với feed-forward, chi phí thêm vài phút',4,4);
    conclude(s,['PSNR tăng 4,2–5,9 dB; độ phủ ảnh 77–90%.','Dùng lại khởi tạo, không train từ đầu.'],['Thêm 126–422 s tối ưu mỗi cảnh.','Chất lượng còn thấp hơn per-scene; vật thể động còn sai.'],['Cải thiện cảnh do Instant NuRec tạo.','Cần cảnh nhanh hơn per-scene, chấp nhận chất lượng thấp hơn.'],'Hybrid đáng tiếp tục, nhưng phải chạy lại với ảnh test tách riêng trước khi so với per-scene.');
    source(s,'Nguồn: tuần 04 §5.4; kiểm tra ảnh đầu vào ngày 30/11.');
    note(s,55,'Hybrid có gain quan sát được. Các mức 126–422 giây thuộc ba cấu hình đã đo, không phải bảo đảm runtime cho mọi cảnh. So với per-scene chưa công bằng vì khác dataset, độ phân giải và còn ảnh test trong đầu vào.',W4+' §5.4; docs/experiments/local/laptop_completion_20261130.md §3');
  }

  // 19 · SLAM: ý tưởng + method
  {
    const s=part(D,'Mỗi khi có ảnh mới, SLAM tự tính xe đang ở đâu, camera hướng về đâu, rồi vẽ thêm phần mới vào bản đồ 3D; nhóm chọn MCGS-SLAM.',1,5);
    gridTable(s,['Thiết kế','Method','Vai trò'],[['Monocular','MonoGS','Tham khảo'],['RGB-D','SplaTAM','Tham khảo'],['Multi-camera RGB','MCGS-SLAM','Thực nghiệm']],.55,2.25,[2.3,2.2,1.4],.55,15);
    visual(s,'mcgs-official.png',6.75,2.2,6.03,3.6);
    takeaway(s,'Khác các hướng khác: SLAM không cần pose camera đầu vào, nó tự ước lượng pose.',6.12);
    source(s,'MonoGS, SplaTAM, MCGS-SLAM (ICRA 2026). Hình thuật toán từ tác giả.',U.mcgs);
    note(s,60,'MCGS-SLAM gồm tracking đa camera, buffer khung chính, mapping và tinh chỉnh toàn cục offline. Nhóm chọn MCGS vì xử lý nhiều camera trên cùng xe. Không nhận khả năng real-time của paper là đã tái hiện trong tool.','https://rmurai.co.uk/projects/GaussianSplattingSLAM/; https://spla-tam.github.io/; '+U.mcgs);
  }

  // 20 · SLAM: pipeline + đầu vào cảm biến
  {
    const s=part(D,'Pipeline và đầu vào cảm biến của MCGS-SLAM',2,5);
    heading(s,'Pipeline',.55,2.02,5.9,18);
    plain(s,['01  Chọn ít nhất 2 camera pinhole để tạo cặp stereo.','02  Tracking: ước lượng vị trí và hướng camera.','03  Mapping: cập nhật bản đồ Gaussian theo khung chính.','04  Căn quỹ đạo về hệ tọa độ thật để chấm điểm.','05  Chấm ảnh ở khung test và sai số quỹ đạo ATE.'],.55,2.45,5.9,.5,15);
    heading(s,'Đầu vào cảm biến',6.9,2.02,5.88,18);
    gridTable(s,['Đầu vào','Yêu cầu'],[['Camera','≥ 2 pinhole; đã chạy 2 (KITTI) và 3 camera trước (Waymo)'],['Fisheye','Bộ nối hiện tại không nhận trực tiếp'],['LiDAR','Không dùng ở bất kỳ giai đoạn nào'],['Pose thật','Chỉ dùng khi chấm ATE']],6.9,2.42,[1.4,4.48],.55,13.5);
    takeaway(s,'SLAM chỉ cần ảnh và calibration, nhưng phải tự ước lượng đúng tỷ lệ khoảng cách.',6.12);
    source(s,'drive2sim/approaches/mcgs.yaml; drive2sim/stages/prep/mcgs.py (select_cameras); tuần 04 §5.3.');
    note(s,60,'Prep chọn ít nhất hai pinhole, bỏ camera chỉ dùng để test. Thư mục Waymo có bốn mục vì lặp camera ghép stereo, không phải bốn camera vật lý. Adapter không tự bảo đảm baseline, hướng extrinsic và tỷ lệ đúng.','drive2sim/stages/prep/mcgs.py:select_cameras; '+W4+' §5.3');
  }

  // 21 · SLAM: kết quả
  {
    const s=part(D,'Kết quả: chạy hết quy trình nhưng quỹ đạo sai tỷ lệ, ảnh dựng lệch',3,5);
    gridTable(s,['Cảnh','Camera','PSNR','SSIM','LPIPS','ATE (m)','Chạy (phút)'],[['KITTI-360 cảnh dài · 864 khung','2 pinhole','10,25','0,388','0,638','21,10','25,7'],['Waymo cao tốc · 198 khung','3 pinhole trước','13,23','0,648','0,771','78,57','6,8']],.55,2.02,[3.2,2.0,1.2,1.2,1.2,1.6,1.83],.4,14);
    bench(s,'08_W1_B_MCGS-SLAM/render/FRONT_1_gt_vs_render.jpg',.55,3.4,6.2,2.1);
    plot(s,'mcgs-scale',7.0,3.4,5.78,2.1);
    cap(s,'Trái: camera trước ở một khung test (ảnh thật | ảnh dựng). Phải: quỹ đạo ước lượng 17,8 m so với 575 m thật.',.55,5.6,12.23);
    t(s,'Giả thuyết: xe chạy 29 m/s trên cao tốc trống nên cặp stereo ít thị sai; trên cảnh Waymo xe chậm, ATE chỉ 1,19 m.',.55,6.0,12.23,.5,15,{bold:true,color:C.accent});
    source(s,'Waymo: benchmark_week04 #8; KITTI: run 3902, tuần 04 §5.3. SLAM = thời gian chạy cả tiến trình, không phải FPS online.');
    note(s,65,'ATE là sai số quỹ đạo sau khi căn về hệ thật, đơn vị mét. Quỹ đạo Waymo đúng hướng, mượt nhưng ngắn hơn thật khoảng 32 lần, tỉ lệ căn 31,65. Không so PSNR held-out 13,23 dB với 26,81 dB keyframe của mẫu Waymo chậm tuần 03. VRAM 402 MiB chưa xác minh phạm vi đo nên không dùng.',BW+'/08_W1_B_MCGS-SLAM/metrics_summary.json; '+BW+'/README.md §8.3; '+W4+' §5.3');
  }

  // 22 · SLAM: kết luận
  {
    const s=part(D,'Kết luận: chưa dùng được cho mô phỏng khi tỷ lệ khoảng cách còn sai',4,5);
    conclude(s,['Không cần LiDAR và pose đầu vào.','Bản đồ cập nhật dần; chạy nhanh (6,8 phút).'],['Sai tỷ lệ khoảng cách; ATE 78,6 m trên cao tốc.','Chưa nhận camera fisheye.'],['Nghiên cứu dựng bản đồ khi xe di chuyển.','Dữ liệu thiếu pose, sau khi tỷ lệ ổn định.'],'Cần kiểm calibration và thử cảnh xe chậm trước khi dùng bản đồ SLAM.');
    source(s,'Nguồn: benchmark_week04 #8, tuần 04 §5.3.');
    note(s,55,'Ưu điểm thiết kế là kết hợp tracking và mapping tăng dần. Kết quả hiện tại cho thấy lỗi tỷ lệ và ATE cao. Các giả thuyết tốc độ, mật độ khung chính và calibration chưa được thử tách riêng.',BW+'/README.md §8.3, §10; '+W4+' §5.3');
  }

  // SLAM: video kết quả
  {
    const s=part(D,'Video kết quả MCGS-SLAM: ảnh thật và ảnh dựng ở các khung test',5,5);
    heading(s,'MCGS-SLAM · Waymo cao tốc · 3 camera trước',.55,2.0,12.23,16);
    video(s,'08_W1_B_MCGS-SLAM',.55,2.4,12.23,4.1);
    note(s,30,'Video từ benchmark tuần 04, run 9b77. Ảnh dựng lệch và mờ vì pose ở khung test sai do quỹ đạo sai tỷ lệ. Video chỉ phát khi trình chiếu .pptx.',BW+'/08_W1_B_MCGS-SLAM/render/compare_gt_vs_render.mp4');
  }

  // 23 · CARLA: các method đã nối thành công
  {
    const s=part(K,'Các method đã nối thành công với CARLA',1,2);
    visual(s,'carla-nurec-api.png',.55,2.02,5.0,2.4);
    t(s,'Drive2Sim làm server gRPC theo proto SensorsimService của NuRec: CARLA gửi vị trí camera và thời điểm, server dựng ảnh từ Gaussian rồi trả về.',.55,4.55,5.0,1.2,14,{valign:'top'});
    gridTable(s,['Method','Đường nối','Camera đưa vào CARLA'],[
      ['Street GS (per-scene)','Đọc run gốc qua Renderer','4 camera, gồm 2 fisheye (3DGUT)'],
      ['Instant NuRec (feed-forward)','PLY tĩnh, dựng bằng gsplat','4 camera'],
      ['Hybrid','PLY sau tối ưu tiếp','4 camera']
    ],5.85,2.02,[2.45,2.3,2.18],.6,13.5);
    source(s,'ARCHITECTURE.md §2.14, §2.20; tuần 03 §5.5; tuần 04 §5.5.',U.carla);
    note(s,80,'CARLA và AlpaSim đã có client cho proto SensorsimService, nên nhóm chỉ làm phía server. Server có hai nguồn ảnh: --ply cho PLY của Instant NuRec hoặc hybrid; --run cho run có Renderer L2. OmniRe cũng có đường --run nhưng chưa có lần chạy được báo cáo. PVG, DeformableGS, BézierGS chưa có renderer cho CARLA; MCGS-SLAM chưa có renderer và bản đồ còn sai tỷ lệ. Run 3DGS chỉ đưa được camera pinhole vào CARLA.',ARCH+' §2.14, §2.20; sim/server/sensorsim.py; sim/carla_drivestudio.py');
  }

  // 24 · CARLA: kết quả chạy thành công
  {
    const s=part(K,'Kết quả chạy thành công trong CARLA',2,2);
    gridTable(s,['Approach · method','Cảnh · camera','Kết quả'],[
      ['Hybrid','KITTI-360 0006 · 4 camera','Chạy hết quỹ đạo: 11.615 khung trong 2523 s; xe theo vật lý CARLA, lái tay được.'],
      ['Per-scene · Street GS','KITTI-360 0003 · 4 camera','Nạp run ~4 s; 35 track xe; ~0,4 s mỗi ảnh.'],
      ['Feed-forward · Instant NuRec','KITTI-360 · 4 camera','Xe chạy 75 s; 4 xe NPC của CARLA được ghép vào ảnh.']
    ],.55,2.02,[2.8,2.9,6.53],.6,14,{win:[0],nameCols:1});
    photo(s,path.join(R,'nurec-carla-npc.jpg'),.55,4.45,3.2,1.55);
    t(s,'Cảnh Instant NuRec chạy trong CARLA: nền là cảnh tái dựng, xe màu xanh là xe NPC của CARLA.',4.0,4.45,8.78,.8,14,{valign:'top'});
    t(s,'CARLA không nạp cảnh 3DGS vào engine: mỗi bước, CARLA gửi vị trí camera, Drive2Sim dựng ảnh từ Gaussian và trả về làm ảnh camera. Cách này đã chạy với per-scene, feed-forward và hybrid.',.55,6.02,12.23,.62,15,{bold:true,color:C.accent,valign:'top'});
    source(s,'Tuần 03 §5.5; tuần 04 §5.5 (máy lab RTX 6000 Ada); ARCHITECTURE.md §2.14 (máy lab 30/11).');
    note(s,95,'Giới hạn còn lại (không đưa lên slide): ở run hybrid, 348 vật có va chạm (290 xe, 43 người, 15 xe đạp) chưa được vẽ vào ảnh Gaussian, bản đồ hai làn dựng gần đúng, cảnh 153,6 triệu Gaussian chỉ khoảng 6 FPS. Street GS mất khoảng 4 phút cho 15 giây mô phỏng ở 10 Hz, chưa real-time. Run Instant NuRec tuần 03 là nguyên mẫu ngoài tool; chưa rõ xe NPC có che khuất đúng theo độ sâu. Chưa có LiDAR mô phỏng và chưa đánh giá lái xe tự hành vòng kín.',W3+' §5.5; '+W4+' §5.5; '+ARCH+' §2.14, §7.1');
  }

  // 25 · So sánh bốn hướng
  {
    const s=base('So sánh bốn hướng tiếp cận','Cùng cảnh Waymo cao tốc cho per-scene và SLAM; NuRec đo riêng trên KITTI-360');
    gridTable(s,['Hướng','Method','Cảnh · camera','PSNR','SSIM','LPIPS','Thời gian','VRAM train'],[
      ['Per-scene','OmniRe + FastGS','Waymo · 5 pinhole','25,92','0,799','0,381','18,7 phút','2,8'],
      ['Per-scene','PVG','Waymo · 5 pinhole','24,01','0,755','0,470','29,0 phút','5,9'],
      ['Per-scene','DeformableGS','Waymo · 5 pinhole','24,04','0,764','0,442','81,8 phút','21,6'],
      ['Online / SLAM','MCGS-SLAM','Waymo · 3 pinhole','13,23','0,648','0,771','6,8 phút','—'],
      ['Feed-forward*','Instant NuRec','KITTI-360 · 3 cảnh','9,27–10,17','—','—','—','—'],
      ['Hybrid*','Instant NuRec → tối ưu tiếp','KITTI-360 · 3 cảnh','13,46–16,04','0,50–0,57','0,52–0,69','126–422 s','—']
    ],.55,2.05,[1.65,2.45,2.05,1.3,1.2,1.2,1.2,1.18],.43,14,{sep:[3,4],best:[0,0,0,'max','max','min','min','min'],bestIn:[[0,1,2,3],[4,5]],win:[0,5]});
    plain(s,['Per-scene: OmniRe hơn PVG 1,9 dB tổng và 8,7 dB vùng xe vì dựng riêng từng xe.','SLAM: ATE 78,6 m; quỹ đạo ngắn hơn thật 32 lần nên ảnh test lệch pose.'],.55,5.35,12.23,.38,15);
    history(s,'* Số lịch sử: ảnh test còn trong đầu vào Instant NuRec; không xếp hạng chung với các dòng Waymo.');
    source(s,'Waymo: benchmark_week04 (RTX 4090, 30.000 bước, một seed). Instant NuRec / hybrid: tuần 04 §5.4 (RTX 6000 Ada).');
    note(s,75,'Khối trên cùng cảnh Waymo cao tốc (segment 83, 198 khung, 575 m), cùng split, RTX 4090, một seed: chênh dưới 0,3 dB coi là ngang. MCGS dùng 3 camera trước và protocol khác nên chỉ so định tính; thời gian là cả tiến trình SLAM. Khối dưới là KITTI-360 0005/0006/0010, GPU khác, ảnh test còn trong đầu vào NuRec. Dòng hybrid là cùng ba cảnh của dòng feed-forward sau khi tối ưu tiếp; thời gian là riêng bước tối ưu.',BW+'/README.md §1–4, §8.3; '+W4+' §5.4');
  }

  // 26 · Bảng tổng hợp benchmark
  {
    const s=base('Bảng tổng hợp benchmark','Bốn hướng, các method đã chạy và metric đo được; in đậm method chính và số tốt nhất trong cùng dataset');
    gridTable(s,['Hướng','Method','Dataset · camera','PSNR','SSIM','LPIPS','Xe','Người','AbsRel','ATE','Train','VRAM','FPS'],[
      ['Per-scene','OmniRe + FastGS','Waymo cao tốc · 5 pinhole','25,92','0,799','0,381','23,75','—','0,042','—','18,7','2,8','69,2'],
      ['','PVG','Waymo cao tốc · 5 pinhole','24,01','0,755','0,470','15,01','—','3,05','—','29,0','5,9','81,6'],
      ['','DeformableGS','Waymo cao tốc · 5 pinhole','24,04','0,764','0,442','14,97','—','0,19','—','81,8','21,6','27,9'],
      ['','PVG không LiDAR','Waymo cao tốc · 5 pinhole','25,02','0,767','0,402','18,10','—','18,1','—','27,0','5,4','94,5'],
      ['','OmniRe + SMPL','Waymo đô thị · 5 pinhole','33,37','0,951','0,056','29,60','23,59','0,014','—','88,8†','4,3','27,6'],
      ['','OmniRe · 3DGUT','KITTI-360 · 2 pinhole + 2 fisheye','23,17','0,792','0,191','22,10','—','0,061','—','30,8†','2,9','53,5'],
      ['','OmniRe · 3DGEER','KITTI-360 · 2 pinhole + 2 fisheye','22,61','0,793','0,165','22,00','—','0,058','—','27,3','3,2','53,5'],
      ['','OmniRe · 3DGEER','KITTI-360 có người · 2 pinhole','27,45','0,852','0,126','22,63','24,60','0,059','—','49,2','2,5','33,6'],
      ['','OmniRe · 3DGEER','KITTI-360 dài 1,29 km · 2 pinhole','20,74','0,651','0,417','15,74','23,28','0,160','—','24,7','2,7','62,8'],
      ['Feed-forward*','Instant NuRec','KITTI-360 · 3 cảnh','9,27–10,17','—','—','—','—','—','—','—','—','—'],
      ['Hybrid*','Instant NuRec → tối ưu tiếp','KITTI-360 · 3 cảnh','13,46–16,04','0,50–0,57','0,52–0,69','—','—','—','—','2,1–7,0','—','—'],
      ['Online / SLAM','MCGS-SLAM','Waymo cao tốc · 3 pinhole','13,23','0,648','0,771','—','—','—','78,57','6,8','—','8,5'],
      ['','MCGS-SLAM','KITTI-360 dài · 2 pinhole','10,25','0,388','0,638','—','—','—','21,10','25,7','—','—']
    ],.55,2.0,[1.15,1.9,2.25,.95,.8,.8,.6,.7,.62,.62,.72,.6,.52],.3,10.5,{sep:[9,10,11],best:[0,0,0,'max','max','min','max','max','min','min','min','min','max'],bestIn:[[0,1,2,3,11],[5,6],[9,10]],win:[0,10],boldRows:[0,9,10,11]});
    t(s,'VRAM: đỉnh bộ nhớ GPU lúc train (GiB), chưa đo lúc render. FPS: tốc độ model vẽ ảnh test sau khi train, chưa gồm hiển thị, chưa phải FPS realtime.\nXe, Người: PSNR vùng xe, vùng người (dB). AbsRel: sai số độ sâu so với LiDAR. ATE: sai số quỹ đạo (m). Train: phút. — chưa đo. † hai run chạy song song.',.55,6.26,12.23,.4,10.5,{color:C.muted,valign:'top'});
    source(s,'benchmark_week04 (RTX 4090, 30.000 bước, một seed). * Instant NuRec / hybrid: tuần 04 §5.4, RTX 6000 Ada, ảnh test còn trong đầu vào. MCGS KITTI: run 3902.');
    note(s,65,'Bảng gom mọi số đo đã có, nhóm theo bốn hướng. Dòng in đậm là method chính của mỗi hướng. Chỉ so trong cùng dataset: ba dòng Waymo cao tốc của per-scene và MCGS cùng cảnh; KITTI-360 và Waymo đô thị là cảnh khác. Train của hybrid là riêng bước tối ưu tiếp (126–422 s). Train của MCGS là thời gian cả tiến trình SLAM. VRAM của MCGS (402 MiB) chưa xác minh phạm vi đo nên để trống. VRAM đổi từ MiB sang GiB (MiB/1024); README benchmark ghi GB theo MiB/1000. FPS của MCGS đo ở 1408×649, KITTI ở 700×700 hoặc 704×188, Waymo ở 960×443.',BW+'/README.md; '+BW+'/*/metrics_summary.json; '+W4+' §5.3–5.4');
  }

  // 27 · Kết luận và đề xuất
  {
    const s=base('Kết luận và đề xuất','Chọn hướng theo dữ liệu, nhãn và mục tiêu sử dụng');
    gridTable(s,['Hướng','Kết luận','Đề xuất'],[
      ['Per-scene','Chất lượng cao nhất; OmniRe dựng được xe và người.','OmniRe + FastGS khi có hộp bao 3D; PVG khi thiếu nhãn.'],
      ['Feed-forward','Nhanh nhưng PSNR thấp, thiếu vật thể động.','Dùng để khởi tạo và xem nhanh.'],
      ['Hybrid','Cải thiện 4,2–5,9 dB so với Instant NuRec; đã chạy CARLA.','Chạy lại với ảnh test tách riêng rồi so với per-scene.'],
      ['Online / SLAM','Sai tỷ lệ khoảng cách trên cao tốc.','Thử lại trên cảnh xe chậm; chưa dùng cho mô phỏng.']
    ],.55,2.02,[2.0,5.0,5.23],.55,14);
    heading(s,'Thí nghiệm tiếp theo',.55,4.85,12.23,19);
    plain(s,['01  Chạy lại Instant NuRec và hybrid với ảnh test tách riêng; lặp nhiều seed.','02  Sửa ngưỡng xóa Gaussian xe của FastGS rồi chạy lại cảnh dài.','03  Đồng bộ vật thể giữa ảnh và vật lý CARLA; đo tốc độ dựng ảnh end-to-end.'],.55,5.25,12.23,.4,14.5);
    source(s,'Đề xuất từ kết quả đã đo; roadmap không phải kết quả đã hoàn thành.');
    note(s,70,'OmniRe + FastGS là ứng viên tốt trên cảnh Waymo đã đo nhưng không mặc định an toàn cho cảnh dài. Feed-forward và hybrid cần rerun sạch trước khi quyết định chất lượng/chi phí. CARLA mới ở mức luồng tích hợp.',W4+' §6–8; '+BW+'/README.md §10');
  }

  // 28 · Q&A: chỉ một dòng chữ, không header/footer
  {
    const s=p.addSlide();n++;s.background={color:C.bg};
    t(s,'Q&A',.55,2.9,12.23,1.4,60,{bold:true,color:C.accent,align:'center'});
    note(s,40,'Khép lại 30 phút; Q&A không tính trong thời lượng này. Tài liệu gốc: OmniRe, NVIDIA Instant NuRec, MCGS-SLAM, CARLA / NuRec docs.',W3+'; '+W4+'; '+ARCH+'; figures/review/SOURCES.md');
  }

  if(n!==30)throw new Error(`Expected 30 slides, got ${n}`);
  const seconds=slideIndex.reduce((sum,r)=>sum+r.seconds,0);
  if(seconds!==1800)throw new Error(`Timing must be 1800s, got ${seconds}`);
  await p.writeFile({fileName:OUT});
  const zip=await JSZip.loadAsync(fs.readFileSync(OUT));
  const cover=await old.file('ppt/slides/slide1.xml').async('nodebuffer');
  zip.file('ppt/slides/slide1.xml',cover);
  // pptxgenjs để hlinkClick rỗng và không ghi p:timing; thêm nút media để video phát được khi trình chiếu.
  for(const name of Object.keys(zip.files).filter(f=>/^ppt\/slides\/slide\d+\.xml$/.test(f))){
    let x=await zip.file(name).async('string');
    if(!x.includes('ppaction://media'))continue;
    x=x.replace(/<a:hlinkClick r:id="" action="ppaction:\/\/media"\/>/g,'');
    const ids=[...x.matchAll(/<p:cNvPr id="(\d+)" name="Media \d+">/g)].map(m=>m[1]);
    const nodes=ids.map((id,k)=>`<p:video><p:cMediaNode vol="80000"><p:cTn id="${k+2}" fill="hold" display="0"><p:stCondLst><p:cond delay="indefinite"/></p:stCondLst></p:cTn><p:tgtEl><p:spTgt spid="${id}"/></p:tgtEl></p:cMediaNode></p:video>`).join('');
    const timing=`<p:timing><p:tnLst><p:par><p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot"><p:childTnLst>${nodes}</p:childTnLst></p:cTn></p:par></p:tnLst></p:timing>`;
    x=x.replace('</p:clrMapOvr></p:sld>','</p:clrMapOvr>'+timing+'</p:sld>');
    zip.file(name,x);
  }
  fs.writeFileSync(OUT,await zip.generateAsync({type:'nodebuffer',compression:'DEFLATE'}));
  const md=['# Drive2Sim — 30-minute Research & Engineering Review','',
    '30 slide, báo cáo mentor. Mỗi hướng tiếp cận gồm: ý tưởng và các method, pipeline và đầu vào cảm biến (pinhole / fisheye, số camera, LiDAR dùng ở giai đoạn nào), kết quả và metric, kết luận với ưu / nhược điểm / trường hợp sử dụng. Tích hợp CARLA là phần riêng (V). Bảng theo kiểu booktabs.','',
    '| Slide | Thời gian | Nội dung trình bày và bằng chứng |','|---|---|---|',
    ...slideIndex.map(r=>`| ${String(r.slide).padStart(2,'0')} | ${r.seconds?Math.floor(r.seconds/60)+':'+String(r.seconds%60).padStart(2,'0'):'Q&A'} | ${r.body.replace(/\n/g,' ').replace(/\|/g,'/')} Nguồn: ${r.refs} |`),
    '', 'Tổng thời lượng gợi ý của 30 slide: 30:00. Q&A nằm ngoài thời lượng này.',
    '', 'Giới hạn: Instant NuRec / hybrid dùng số lịch sử còn ảnh đánh giá trong đầu vào; mỗi cấu hình benchmark chạy một seed.'];
  fs.writeFileSync(path.join(__dirname,'review-outline.md'),md.join('\n')+'\n');
  console.log(`Written ${n} slides; presenter timing ${seconds/60} min.`);
}
main().catch(e=>{console.error(e);process.exit(1);});
