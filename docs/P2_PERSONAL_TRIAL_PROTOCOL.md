# P2 个人端真实试采与独立评估协议（盲标、隐私合规、待采集指标模板）

> 本协议用于验证**真实学习者正常看课**时，接入摄像头（动作规则 / 动作规则+深度模型）是否相对“纯播放行为 + 课程先验”带来稳定收益。

## 1. 试采与盲标流程（防诱导偏差）

1. **正常看课**：学习者在本地开启系统看完一节 15–45 分钟真实网课（日常看课不保存人脸视频或原始帧）。
2. **先冻结推荐，再盲标**：
   - 视频结束时，后端冻结 5 组对照的推荐输出（暂不向学习者展示）；
   - 学习者**独立**在课程分段列表中勾出自己觉得最难的 1–2 个片段，或选择「都能跟上」（记为 `blind_self_report_ids: []`）；
   - 盲标提交后，才向学习者展示 Top-2 推荐卡片。
3. **在线反馈隔离**：学习者点击推荐卡片产生的 `click_rec` 仅允许用于**后续新会话**的 `OnlinePersonalAdapter` 权重更新，不得回流影响当前会话评估。
4. **划分方式**：
   - 按 `participant_id` 做参与者独立汇总（报告每人宏平均 `participant_macro_hit1`）；
   - 另留出至少 1 门整门新课标记 `is_heldout_course: true`，评估跨课程泛化。

## 2. 匿名试采数据格式（零人脸、零原始视频）

每条记录仅保存脱敏时间戳、匿名评分与盲标 ID，可用 `backend/eval/personal_study_eval.py` 直接跑出 5 组对照：

```json
{
  "dataset_kind": "real_personal_trial",
  "sessions": [
    {
      "session_id": "trial_u01_c01",
      "participant_id": "u01",
      "course_id": "os_paging",
      "is_heldout_course": true,
      "blind_self_report_ids": ["seg_3"],
      "gt_start_sec": 412.0,
      "segments": [
        {"id": "seg_1", "title": "虚拟内存概述", "start_sec": 0, "end_sec": 180, "prior_difficulty": 0.4},
        {"id": "seg_3", "title": "多级页表地址变换", "start_sec": 390, "end_sec": 560, "prior_difficulty": 0.72}
      ],
      "events": [],
      "cv_points": [
        {"video_time": 415.0, "s_cv_rules": 0.74, "s_cv_calibrated": 0.71, "vis_confidence": 0.88, "is_away": false}
      ],
      "subtitles": []
    }
  ]
}
```

## 3. 运行命令与待采集结果表

```powershell
.\.venv\Scripts\python.exe -m backend.eval.personal_study_eval --input path\to\real_trial.json --output-json trial_report.json
```

| 对照组（均统一分段与 Top-2） | 课程先验 | Hit@1 | Hit@2 | 静默困惑 Hit@1 | 无困难误报率 | 有效视觉覆盖率 | 命中切点 MAE(s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 行为 + 课程先验 | 是 | 待采集 | 待采集 | 待采集 | 待采集 | N/A | 待采集 |
| 行为 + 动作规则 + 先验 | 是 | 待采集 | 待采集 | 待采集 | 待采集 | 待采集 | 待采集 |
| 行为 + 动作规则 + 深度融合 + 先验 | 是 | 待采集 | 待采集 | 待采集 | 待采集 | 待采集 | 待采集 |
| 纯视觉(动作规则) + 先验 | 是 | 待采集 | 待采集 | 待采集 | 待采集 | 待采集 | 待采集 |
| 纯视觉(规则+深度) + 先验 | 是 | 待采集 | 待采集 | 待采集 | 待采集 | 待采集 | 待采集 |
