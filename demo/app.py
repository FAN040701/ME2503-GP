"""python app.py [--port 8765] [--no-browser]"""
import argparse, socket, threading, time, webbrowser
import uvicorn

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8765);p.add_argument('--no-browser',action='store_true');a=p.parse_args()
    def open_when_ready():
        for _ in range(200):
            try:
                with socket.create_connection(('127.0.0.1',a.port),timeout=.1):pass
                webbrowser.open(f'http://127.0.0.1:{a.port}');return
            except OSError:time.sleep(.1)
    if not a.no_browser:threading.Thread(target=open_when_ready,daemon=True).start()
    uvicorn.run('app.server:app',host='127.0.0.1',port=a.port,log_level='warning')
