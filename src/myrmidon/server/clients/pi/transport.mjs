// Pi installs its own fetch at startup. Keep both of its HTTP clients on the
// assignment's private pipes. Only the parent holds the relay credential.
let serial = 0;
const pending = new Map();
process.on("message", ({id, status, type, body}) => {
    pending.get(id)(new Response(body, {status, headers: {"content-type": type}}));
    pending.delete(id);
    if (!pending.size) process.channel.unref();
});
process.channel.unref();

async function localFetch(input, init) {
    const request = new Request(input, init);
    const body = request.method === "POST" ? await request.json() : null;
    return new Promise(resolve => {
        const id = ++serial;
        pending.set(id, resolve);
        process.channel.ref();
        process.send({id, url: request.url, body});
    });
}

Object.defineProperty(globalThis, "fetch", {get: () => localFetch, set: () => {}});
