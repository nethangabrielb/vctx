import { Rpc } from "@opencode/plugin/rpc";

const session = { type: "string" } as const;
const target = {
  type: "object", properties: { sessionID: session }, required: ["sessionID"], additionalProperties: false,
} as const;
const message = {
  type: "object", properties: { text: { type: "string" } }, required: ["text"], additionalProperties: false,
} as const;

export const Vctx = Rpc.define({
  id: "vctx",
  methods: {
    status: {
      input: {
        type: "object", properties: { sessionID: session, columns: { type: "integer", minimum: 1 } },
        required: ["sessionID", "columns"], additionalProperties: false,
      },
      output: {
        type: "object", properties: { line: { type: "string" }, details: { type: "string" } },
        required: ["line", "details"], additionalProperties: false,
      },
    },
    manifest: { input: target, output: message },
    flush: { input: target, output: message },
  },
  events: {
    changed: {
      schema: {
        type: "object", properties: { sessionID: session, notice: { type: "string" } },
        required: ["sessionID"], additionalProperties: false,
      },
    },
  },
});
