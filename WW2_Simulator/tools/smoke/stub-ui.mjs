class Form {
  constructor() { return new Proxy(this, { get: (t, k) => (k === "show" ? async () => ({ canceled: true }) : k in t ? t[k] : () => t.proxy) }); }
}
export class ActionFormData { title() { return this; } body() { return this; } button() { return this; } async show() { return { canceled: true }; } }
export class ModalFormData { title() { return this; } slider() { return this; } async show() { return { canceled: true }; } }
export class MessageFormData {}
export { Form };
