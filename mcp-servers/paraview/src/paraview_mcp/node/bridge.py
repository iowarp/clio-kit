"""The page side of a view: the script trame's page runs inside the frame that
hosts it, and the token a request to the node half must carry."""

from __future__ import annotations

from typing import Any

TOKEN_HEADERS = ("X-Clio-Service-Token",)

# Posts the bridge state and the link state to the page that frames trame.
BRIDGE_JS = r"""
(function () {
  function post(message) {
    try { window.parent.postMessage(message, '*'); } catch (e) { /* no parent */ }
  }
  var down = null;
  // A click that did not move is a pick; ParaView finds what is under it.
  document.addEventListener('pointerdown', function (e) {
    down = e.button === 0 ? { x: e.clientX, y: e.clientY } : null;
  }, true);
  document.addEventListener('pointerup', function (e) {
    var start = down;
    down = null;
    if (!start || !window.trame || !e.target.closest || !e.target.closest('.clio-view')) return;
    if (Math.abs(e.clientX - start.x) + Math.abs(e.clientY - start.y) > 4) return;
    var canvas = Array.prototype.find.call(document.querySelectorAll('.clio-view canvas'), function (c) {
      var r = c.getBoundingClientRect();
      return e.clientX >= r.left && e.clientX <= r.right && e.clientY >= r.top && e.clientY <= r.bottom;
    });
    if (!canvas) return;
    var box = canvas.getBoundingClientRect();
    var camera = null;
    try { camera = window.trame.refs.view.getCamera(); } catch (err) { camera = null; }
    window.trame.trigger('clio_pick', [e.clientX - box.left, box.height - (e.clientY - box.top),
      box.width, box.height, camera]);
  }, true);
  function start() {
    var trame = window.trame;
    if (!trame || !trame.state || !trame.state.watch) { setTimeout(start, 50); return; }
    trame.state.watch(['clio_bridge'], function (bridge) {
      if (bridge) post({ type: 'clio.paraview.state', state: bridge });
    });
    // On a closed link trame swaps its page for a "Connection closed" notice on the
    // next render, which would hide the last picture the view promises to keep. The
    // close runs before that render, so the picture is copied out of trame's page
    // first and laid over the notice; a reconnect reloads the page and drops it.
    // Only a picture that showed is kept: a page whose first picture never came has
    // only an empty canvas, and keeping that would tell the host a picture is there.
    var lastPicture = null;
    var localCanvas = null;
    // Set once this page's link or its pvserver went: it draws nothing more, so a
    // picture it still loads (the remote view refits to a frame the view's status
    // line shortened, and the node sends one last frame) is not a new picture, and
    // the view must not drop the kept one for it.
    var gone = false;
    // The view's own status line says what happens next (it joins again, or why it
    // ended); trame's notice under the kept picture would say "closed" beside it,
    // and a host that reads the page's text sees it through any cover.
    function hideTrame() {
      if (document.getElementById('clio-gone-style')) return;
      var style = document.createElement('style');
      style.id = 'clio-gone-style';
      style.textContent = 'body * { visibility: hidden !important; }'
        + ' #clio-kept-picture, #clio-kept-picture * { visibility: visible !important; }';
      (document.head || document.documentElement).appendChild(style);
    }
    function pageGone() {
      gone = true;
      keepPicture();
      hideTrame();
    }
    function keepPicture() {
      if (document.getElementById('clio-kept-picture')) return;
      var source = lastPicture && lastPicture.isConnected ? lastPicture
        : localCanvas && localCanvas.isConnected ? localCanvas : null;
      if (!source) return;
      var rect = source.getBoundingClientRect();
      if (rect.width < 10 || rect.height < 10) return;
      // The picture at its own pixel size (an img's natural size, a canvas's buffer),
      // fitted in its box as the page shows it (letterboxed, not stretched).
      var natural = [source.naturalWidth || source.width || rect.width,
        source.naturalHeight || source.height || rect.height];
      var fit = Math.min(rect.width / natural[0], rect.height / natural[1]);
      var shown = [natural[0] * fit, natural[1] * fit];
      var at = [rect.left + (rect.width - shown[0]) / 2, rect.top + (rect.height - shown[1]) / 2];
      // The copy is of the whole page, the picture where the page shows it and the
      // rest in the page's colour, so the view lays it where this page was: the
      // front's copy, shown by a view loaded again, sits there too.
      var page = [document.documentElement.clientWidth || window.innerWidth,
        document.documentElement.clientHeight || window.innerHeight];
      var scale = 1 / fit;
      var background = getComputedStyle(document.body).backgroundColor || 'transparent';
      var copy = document.createElement('canvas');
      copy.width = Math.round(page[0] * scale);
      copy.height = Math.round(page[1] * scale);
      try {
        var context = copy.getContext('2d');
        context.fillStyle = background;
        context.fillRect(0, 0, copy.width, copy.height);
        context.drawImage(source, at[0] * scale, at[1] * scale, natural[0], natural[1]);
      } catch (e) { return; }
      copy.style.cssText = 'position:absolute;left:0;top:0;width:' + page[0] + 'px;height:'
        + page[1] + 'px';
      var cover = document.createElement('div');
      cover.id = 'clio-kept-picture';
      cover.style.cssText = 'position:fixed;inset:0;z-index:2147483647;background:' + background;
      cover.appendChild(copy);
      document.body.appendChild(cover);
      // The view page keeps it too: a reload of this page, or a page that cannot
      // load once ParaView is gone, would drop the copy laid over it here.
      try {
        post({ type: 'clio.paraview.picture', url: copy.toDataURL('image/png'),
          left: 0, top: 0, width: page[0], height: page[1], background: background });
      } catch (e) { /* a picture that cannot be read stays in this page only */ }
    }
    function linkDown() {
      pageGone();
      post({ type: 'clio.paraview.link', up: false });
    }
    var client = trame.client;
    if (client && client.onConnectionClose) {
      client.onConnectionClose(linkDown);
      client.onConnectionError(linkDown);
    }
    post({ type: 'clio.paraview.link', up: true });
    // The page drew a scene it was sent, or could not (vtkjs_patch.py): the node
    // half sends the next one then. A drawn scene is a picture the person sees, told
    // as a remote picture is, so the view's report and count cover both modes.
    window.addEventListener('vtk-scene-loaded', function (e) {
      var detail = (e && e.detail) || {};
      trame.trigger('clio_scene_loaded', [!!detail.ok, String(detail.error || '').slice(0, 300)]);
      if (!detail.ok || gone) return;
      var canvas = document.querySelector('.clio-view canvas');
      if (!canvas) return;
      var first = !localCanvas;
      localCanvas = canvas;
      if (first) post({ type: 'clio.paraview.drawn' });
    });
    // The view page answers with the host's theme and colours (theme.py).
    post({ type: 'clio.paraview.ready' });
    // A frame that mounts or resizes (a tab moved, the canvas maximized, the host
    // remounted the app) asks for a fresh picture at its own size: in remote mode
    // nothing else would draw it until the next drag. The images are shared by every
    // page of the view, and a page that went mid-drag or at another size leaves that
    // shared state behind, so the ask carries this page's size and says whether it has
    // a picture yet. Until a full-size picture shows, it asks again, backing off.
    // Each ask waits for the node's answer before the next goes: a fresh picture is
    // a full render, seconds over a slow link, and the node takes a page's asks one
    // after another. Asks sent on a timer queued faster than they were drawn, and the
    // queue held the node: its health, commands and follow went unanswered for
    // minutes. A page whose answered asks at one size still show no full-size picture
    // stops asking (ASK_TRIES) until its size, visibility or mode changes.
    var ASK_TRIES = 4;
    var drawnAt = '';
    var shown = false;
    var redraw = null;
    var again = null;
    var tries = 0;
    var asking = false;
    var wanted = false;
    var toldShape = '';
    function boxSize() {
      var box = document.querySelector('.clio-view');
      var r = box ? box.getBoundingClientRect() : null;
      return r ? [Math.round(r.width), Math.round(r.height)] : [0, 0];
    }
    function answered() {
      asking = false;
      if (wanted) { send(); return; }
      if (shown) return;
      tries += 1;
      if (tries >= ASK_TRIES) {
        console.warn('clio: no full-size picture showed after ' + tries + ' answered redraws');
        return;
      }
      again = setTimeout(function () { if (!shown) send(); }, Math.min(8000, 1000 * 2 ** (tries - 1)));
    }
    function send() {
      if (asking) { wanted = true; return; }
      wanted = false;
      clearTimeout(again);
      if (gone) return;
      var size = boxSize();
      if (size[0] < 10 || size[1] < 10 || document.hidden) return;
      if (trame.state.get && trame.state.get('viewMode') !== 'remote') {
        // The browser draws with the node's camera, fitted for the shape the node
        // knows: say this page's, once per size.
        var key = size[0] + 'x' + size[1];
        if (key !== toldShape) {
          toldShape = key;
          trame.trigger('clio_shape', [size[0], size[1]]);
        }
        return;
      }
      if (trame.state.get && trame.state.get('clio_lost')) return;
      asking = true;
      Promise.resolve()
        .then(function () { return trame.trigger('clio_redraw', [size[0], size[1], !shown]); })
        .then(answered, answered);
    }
    function ask() {
      clearTimeout(redraw);
      clearTimeout(again);
      shown = false;
      tries = 0;
      redraw = setTimeout(send, 300);
    }
    ask();
    window.addEventListener('resize', ask);
    document.addEventListener('visibilitychange', ask);
    trame.state.watch(['viewMode'], ask);
    (function watch() {
      var box = document.querySelector('.clio-view');
      if (!box || !window.ResizeObserver) { setTimeout(watch, 200); return; }
      new ResizeObserver(ask).observe(box);
    })();
    // A remote picture can land well after the page starts (a pvserver over a
    // forwarded link), and again after each resize; say when a full-size one shows
    // for the current size, so a host that looked early and saw nothing looks again.
    var toldAt = 0;
    var untold = 0;
    (function watchPicture() {
      var box = document.querySelector('.clio-view');
      if (!box) { setTimeout(watchPicture, 200); return; }
      box.addEventListener('load', function (e) {
        var img = e.target;
        if (gone || !img || img.tagName !== 'IMG') return;
        var rect = img.getBoundingClientRect();
        var size = Math.round(rect.width) + 'x' + Math.round(rect.height);
        if (rect.width < 1 || rect.height < 1 || img.naturalWidth < rect.width * 0.9) return;
        // A picture drawn for another shape (the view's size before this page, kept
        // by the pictures its follow sends) fills the width of a narrow, tall frame as
        // a thin band: it is not this page's picture, so the page keeps asking.
        var shape = (img.naturalWidth / Math.max(1, img.naturalHeight)) / (rect.width / rect.height);
        if (shape > 1.1 || shape < 1 / 1.1) return;
        shown = true;
        lastPicture = img;
        // The node half counts the pictures its viewers really show, told at
        // most every two seconds while a drag streams them.
        untold += 1;
        var now = Date.now();
        if (size !== drawnAt || now - toldAt > 2000) {
          trame.trigger('clio_drawn', [size, untold]);
          toldAt = now;
          untold = 0;
        }
        if (size === drawnAt) return;
        drawnAt = size;
        post({ type: 'clio.paraview.drawn' });
      }, true);
    })();
    // The pvserver connection closed: keep the picture and tell the view, which
    // asks the front whether ParaView joins its pvserver again or has ended.
    trame.state.watch(['clio_lost'], function (text) {
      if (!text) return;
      pageGone();
      post({ type: 'clio.paraview.lost', text: text });
    });
    if (trame.state.get && trame.state.get('clio_lost')) {
      pageGone();
      post({ type: 'clio.paraview.lost', text: trame.state.get('clio_lost') });
    }
  }
  start();
})();
"""


def token_from(request: Any) -> str | None:
    """The token a request carries, from the bearer header or the CLIO header."""
    auth = request.headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    for name in TOKEN_HEADERS:
        if request.headers.get(name):
            return request.headers[name].strip()
    return None
