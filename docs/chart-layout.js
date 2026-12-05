/** Keep responsive Vega charts from shrinking to their action menu inside Shinylive. */
function fixChartLayout(event) {
    const frame = event.target;
    if (!(frame instanceof HTMLIFrameElement)) {
        return;
    }

    const frameDocument = frame.contentDocument;
    if (!frameDocument?.head || frameDocument.getElementById('chart-layout')) {
        return;
    }

    const style = frameDocument.createElement('style');
    style.id = 'chart-layout';
    style.textContent = '.shiny-ipywidget-output .vega-embed { width: 100%; }';
    frameDocument.head.append(style);
    const frameWindow = frameDocument.defaultView;
    frameWindow?.dispatchEvent(new frameWindow.Event('resize'));
}

document.addEventListener('load', fixChartLayout, true);
