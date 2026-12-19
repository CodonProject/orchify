import { describe, it, expect } from "vitest";
import { buildProgressTree } from "./progressTree";

describe("progress tree", () => {
  it("combines manage_work with the latest checklist plan", () => {
    const roots = buildProgressTree({
      created: 1,
      updated: 10,
      state: "running",
      work: [
        {
          id: "1",
          kind: "goal",
          title: "研究",
          parent: "",
          state: "start",
          evidence: "",
        },
      ],
      events: [
        { id: "old", type: "plan", text: "- [x] 旧任务\n- [ ] 旧待办" },
        {
          id: "new",
          type: "plan",
          text: "## 第九轮\n- [x] 已完成步骤\n- [ ] 待规划步骤\n  - 细节说明",
        },
      ],
    });
    expect(roots).toHaveLength(1);
    const goal = roots[0];
    expect(goal.children).toHaveLength(1);
    const plan = goal.children[0];
    expect(plan.title).toBe("第九轮");
    expect(plan.state).toBe("start");
    expect(plan.children[0]).toMatchObject({
      title: "已完成步骤",
      state: "complete",
    });
    expect(plan.children[1]).toMatchObject({
      title: "待规划步骤",
      state: "pending",
      evidence: "细节说明",
    });
  });
  it("adds a planned frontier when everything is complete", () => {
    const roots = buildProgressTree({
      work: [
        {
          id: "1",
          kind: "goal",
          title: "目标",
          parent: "",
          state: "complete",
          evidence: "完成",
        },
      ],
      events: [],
      created: 1,
      updated: 2,
      state: "done",
    });
    expect(roots[0].children[0]).toMatchObject({
      state: "pending",
      placeholder: true,
    });
  });
});
