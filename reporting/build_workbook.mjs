import fs from 'node:fs/promises';
import path from 'node:path';
import { Workbook, SpreadsheetFile } from '@oai/artifact-tool';

const [input, outputDir] = process.argv.slice(2);
const data = JSON.parse(await fs.readFile(input, 'utf8'));
const wb = Workbook.create();
const sheets = {};
for (const name of ['Summary', ...(data.comparisons?.length ? ['Experiments'] : []), 'Detection history', 'Classification history', 'Confusion matrices', 'Class metrics']) {
  sheets[name] = wb.worksheets.add(name);
  sheets[name].showGridLines = false;
}
function block(sheet, startRow, rows) {
  if (!rows.length) return;
  const keys = Object.keys(rows[0]);
  for (const row of rows) for (const key of Object.keys(row)) if (!keys.includes(key)) keys.push(key);
  const matrix = [keys, ...rows.map(row => keys.map(k => row[k] ?? null))];
  const range = sheet.getRangeByIndexes(startRow-1, 0, matrix.length, keys.length);
  range.values = matrix;
  range.format.font = {name:'Arial', size:10, color:'#24364B'};
  range.format.rowHeight = 22;
  range.format.columnWidthPx = 150;
  range.format.verticalAlignment = 'center';
  sheet.getRangeByIndexes(startRow-1,0,1,keys.length).format = {
    fill:'#24364B',font:{name:'Arial',size:10,bold:true,color:'#FFFFFF'},rowHeight:30
  };
  for(let i=0;i<keys.length;i++) {
    if (['value','precision','recall','f1','ap50','accuracy','macro_precision','macro_recall','macro_f1','map50','map50_95','train_accuracy','roc_auc','detection_map50_95'].includes(keys[i]))
      sheet.getRangeByIndexes(startRow,i,rows.length,1).setNumberFormat('0.00%');
    if (keys[i].includes('loss') || keys[i] === 'val_cross_entropy')
      sheet.getRangeByIndexes(startRow,i,rows.length,1).setNumberFormat('0.0000');
    if (keys[i]==='lr') sheet.getRangeByIndexes(startRow,i,rows.length,1).setNumberFormat('0.00E+00');
  }
  return keys;
}
function title(sheet, text) {
  sheet.getRange('A2').values = [[text]];
  sheet.getRange('A2').format.font = {name:'Arial',size:15,bold:true,color:'#24364B'};
  sheet.getRange('A2').format.rowHeight=28;
}
const summary = sheets.Summary;
if(data.comparisons?.length) {
  title(sheets.Experiments,'Inference experiments on the validation split');
  block(sheets.Experiments,5,data.comparisons);
  sheets.Experiments.getRange('A5:A15').format.columnWidthPx=230;
}
title(summary,'Strawberry maturity performance');
summary.tabColor='#24364B';
block(summary,4,data.summary);
summary.getRange('A4:A80').format.columnWidthPx=330;
summary.getRange('B4:B80').format.columnWidthPx=165;
summary.getRange('C4:C80').format.columnWidthPx=75;
summary.getRange('D4:D80').format.columnWidthPx=170;
summary.getRange('E4:E80').format.columnWidthPx=105;
let noteRow=data.summary.length+7;
for(const note of data.notes) {
  summary.getRange(`A${noteRow++}`).values=[[note]];
}
for(const [name,rows,source] of [
  ['Detection history',data.detection_history,data.sources.detection],
  ['Classification history',data.classification_history,data.sources.classification],
  ['Class metrics',data.per_class,data.sources.evaluation]]) {
  const sheet=sheets[name]; title(sheet,name);
  sheet.getRange('A3').values=[[`Source: ${source}`]];
  block(sheet,5,rows);
  if(rows.length) sheet.freezePanes.freezeRows(5);
  if(name==='Class metrics') sheet.getRange('A5:A40').format.columnWidthPx=270;
}
let chartRow=noteRow+2;
for(const [name,rows,columns,chartTitle] of [
  ['Detection history',data.detection_history,['D','E'],'Detection: validation AP'],
  ['Classification history',data.classification_history,['D','E'],'GT-patch classification: validation accuracy and F1']]) {
  if(!rows.length) continue;
  // Find metric columns by their actual source keys; optional new loss fields may shift them.
  const keys=Object.keys(rows[0]);
  const wanted=name.startsWith('Detection')?['map50','map50_95']:['accuracy','macro_f1'];
  const source=sheets[name];
  const ranges=[source.getRangeByIndexes(4,keys.indexOf('epoch'),rows.length+1,1),
    ...wanted.map(k=>source.getRangeByIndexes(4,keys.indexOf(k),rows.length+1,1))];
  const chart=summary.charts.add('line',ranges);
  chart.title=chartTitle;
  chart.titleTextStyle.fontSize=12;
  chart.titleTextStyle.typeface='Arial';
  chart.setPosition(`A${chartRow}`,`F${chartRow+18}`);
  chart.legend={position:'top',textStyle:{typeface:'Arial'}};
  chart.xAxis={axisType:'textAxis',textStyle:{typeface:'Arial'}};
  chart.yAxis={numberFormatCode:'0%',numberFormatSourceLinked:false,textStyle:{typeface:'Arial'}};
  chart.series.items.forEach((series,i)=>{series.line={fill:['#2769A0','#AB304B'][i],style:'solid',width:2};});
  console.log(chart.series.items.map(s=>({formula:s.formula,categoryFormula:s.categoryFormula})));
  chartRow+=20;
}
const cm=sheets['Confusion matrices'];
title(cm,'Confusion matrices: rows true, columns predicted');
let row=5;
for(const m of data.matrices) {
  cm.getRange(`A${row}`).values=[[m.title]];
  cm.getRange(`A${row}`).format.font={name:'Arial',size:11,bold:true};
  block(cm,row+2,m.values.map((values,i)=>({true_class:m.labels[i],...Object.fromEntries(m.labels.map((name,j)=>[name,values[j]]))})));
  const n=m.labels.length;
  const grid=cm.getRangeByIndexes(row+2,1,n,n);
  grid.conditionalFormats.add('colorScale',{colors:['#F3F7FC','#4685B9'],thresholds:['min','max']});
  // Derive row support and recall directly from the matrix, so edits recalculate.
  const supportCol=n+1, recallCol=n+2;
  cm.getCell(row+1,supportCol).values=[['Support']];
  cm.getCell(row+1,recallCol).values=[['Recall']];
  const last=String.fromCharCode(65+n);
  for(let i=0;i<n;i++) {
    const r=row+3+i;
    cm.getCell(r-1,supportCol).formulas=[[`=SUM(B${r}:${last}${r})`]];
    cm.getCell(r-1,recallCol).formulas=[[`=IF(${String.fromCharCode(65+supportCol)}${r}=0,"n.a.",${String.fromCharCode(66+i)}${r}/${String.fromCharCode(65+supportCol)}${r})`]];
  }
  cm.getRangeByIndexes(row+2,recallCol,n,1).setNumberFormat('0.00%');
  if(n===8) cm.getCell(row+2+7,recallCol).values=[['n.a.']];
  row+=n+6;
}
cm.getRange(`A5:A${Math.max(row,6)}`).format.columnWidthPx=215;
cm.getRange(`B5:K${Math.max(row,6)}`).format.columnWidthPx=112;
if(data.matrices.length) {
  const first=data.matrices[0];
  const original=first.values[0][0];
  const total=first.values[0].reduce((a,b)=>a+b,0);
  cm.getRange('B8').values=[[original+1]];
  wb.recalculate();
  const support=cm.getCell(7,first.labels.length+1).values[0][0];
  const recall=cm.getCell(7,first.labels.length+2).values[0][0];
  if(support!==total+1 || Math.abs(recall-(original+1)/(total+1))>1e-10)
    throw new Error('Confusion-matrix formula recalculation failed');
  cm.getRange('B8').values=[[original]];
}
wb.recalculate();
console.log((await wb.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#NUM!',options:{useRegex:true,maxResults:15},maxChars:1000})).ndjson);
console.log((await wb.inspect({kind:'table',range:'Confusion matrices!I8:J14',include:'values,formulas',tableMaxRows:7,tableMaxCols:2,maxChars:1200})).ndjson);
await fs.mkdir(outputDir,{recursive:true});
for(const [name,sheet] of Object.entries(sheets)) {
  const preview=await wb.render({sheetName:name,range:name==='Summary'?`A1:F${chartRow}`:name==='Confusion matrices'?`A1:K${Math.max(row-2,15)}`:undefined,
    autoCrop:'all',scale:1,format:'png'});
  await fs.writeFile(path.join(outputDir,`preview_${name.replaceAll(' ','_')}.png`),new Uint8Array(await preview.arrayBuffer()));
}
const xlsx=await SpreadsheetFile.exportXlsx(wb);
await xlsx.save(path.join(outputDir,'performance_report.xlsx'));
console.log(`Workbook saved: ${outputDir}`);
