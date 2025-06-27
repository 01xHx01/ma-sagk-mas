"""
@File: perception_gui$.py
@Author: 10045
@Date: 2025/6/26
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import { useState } from "react"
import { Card, CardContent } from "@/components/ui/card"
import { Input } from "@/components/ui/input"
import { Button } from "@/components/ui/button"
import { Textarea } from "@/components/ui/textarea"
import { v4 as uuidv4 } from "uuid"

# ===================================================================
#                             MAIN
# ===================================================================

export default function PerceptionGUI() {
  const [inputType, setInputType] = useState("user_input")
  const [agentId, setAgentId] = useState("agent_001")
  const [text, setText] = useState("")
  const [output, setOutput] = useState(null)
  const [taskId, setTaskId] = useState("")

  const handleSubmit = async () => {
    const newTaskId = inputType === "user_input" ? uuidv4() : taskId || "task_unknown"
    const payload = {
      input: text,
      agent_id: agentId,
      type: inputType,
      task_id: newTaskId
    }
    setTaskId(newTaskId)
    const res = await fetch("/api/perception", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    })
    const data = await res.json()
    setOutput(data)
  }

  return (
    <div className="max-w-xl mx-auto space-y-4 p-4">
      <Card>
        <CardContent className="space-y-2 pt-4">
          <label className="block text-sm font-medium">Input Type</label>
          <select
            className="w-full border rounded p-2"
            value={inputType}
            onChange={(e) => setInputType(e.target.value)}
          >
            <option value="user_input">User Command</option>
            <option value="feedback">Feedback</option>
            <option value="self_state">Self State</option>
            <option value="env_change">Environment Change</option>
            <option value="agent_msg">Agent Message</option>
            <option value="ext_knowledge">External Knowledge</option>
          </select>

          <label className="block text-sm font-medium">Agent ID</label>
          <Input value={agentId} onChange={(e) => setAgentId(e.target.value)} />

          <label className="block text-sm font-medium">Input Content</label>
          <Textarea value={text} onChange={(e) => setText(e.target.value)} rows={5} />

          <Button onClick={handleSubmit}>Send to Perception</Button>
        </CardContent>
      </Card>

      {taskId && (
        <div className="text-sm text-muted-foreground">Task ID: {taskId}</div>
      )}

      {output && (
        <Card>
          <CardContent className="pt-4 text-sm whitespace-pre-wrap">
            <pre>{JSON.stringify(output, null, 2)}</pre>
          </CardContent>
        </Card>
      )}
    </div>
  )
}