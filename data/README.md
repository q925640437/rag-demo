# data/

把要索引的文档放在这里（PDF / DOCX / TXT，支持子目录），然后在网页点“建立索引”，或调用：

```json
POST /index  {"dir": "data"}
```

`data/uploads/` 是网页上传接口的落盘目录，会被一并索引。
本方仓库不附带示例文档（见 `.gitignore` 中 `data/*.pdf`）。
