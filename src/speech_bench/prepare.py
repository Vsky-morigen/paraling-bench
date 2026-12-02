"""Import the reviewed workbook; no inference of missing gold or permissions."""
from pathlib import Path
from .data import file_hash, read_bank, save


def prepare(workbook_path: Path, output: Path) -> None:
    import json
    import openpyxl
    if output.exists():
        raise ValueError('prepare: output already exists')
    wb=openpyxl.load_workbook(workbook_path,read_only=True,data_only=True)
    items=[]
    try:
        for sheet,module in [('读法题库','读法'),('工具题库','工具任务'),('问答题库','知识问答')]:
            rows=wb[sheet].iter_rows(min_row=4,values_only=True)
            headers=next(rows)
            for values in rows:
                row=dict(zip(headers,values))
                if not row.get('样本ID'):
                    continue
                item={'id':row['样本ID'],'module':module,'category':row['分类'],'subcategory':row['细分类'],
                      'source':row['实际来源'],'source_id':row['原记录ID'],'source_url':row['来源链接'],
                      'license':row['许可'],'review_comment':row.get('审核意见') or '',
                      'workbook_sha256':file_hash(workbook_path),'options':[],'tools':[]}
                if module=='读法':
                    gold=row['允许读法／目标拼音']
                    item.update(text=row['待朗读文本'],context=row.get('场景／朗读要求') or '',target=row['目标片段'],
                                gold=json.loads(gold) if gold.startswith('{') else gold)
                elif module=='工具任务':
                    item.update(text=row['中文用户请求'],context=row.get('时间／交互约定') or '',
                                gold=json.loads(row['标准调用JSON']),tools=json.loads(row['本题完整工具定义JSON（供模型）']),
                                model_output_instructions=row['模型输出规范（供模型）'])
                else:
                    item.update(text=row['中文题干'],options=[row['选项'+c] for c in 'ABCD'],gold=row['答案字母'])
                items.append(item)
    finally:
        wb.close()
    # Validate before publishing the requested file.
    import tempfile
    with tempfile.TemporaryDirectory() as temp:
        candidate=Path(temp)/'questions.json'; save(candidate,items); read_bank(candidate)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x',encoding='utf-8') as stream:
        json.dump(items,stream,ensure_ascii=False,indent=2)
