"""
SVN同步与图库变更检测模块
"""


import os
import subprocess

class SvnSync:
    def __init__(self, repo_url, local_path):
        self.repo_url = repo_url
        self.local_path = local_path

    def update(self):
        """执行SVN更新或检出"""
        if not os.path.exists(self.local_path) or not os.path.isdir(os.path.join(self.local_path, '.svn')):
            print(f"首次检出: {self.repo_url} -> {self.local_path}")
            cmd = ["svn", "checkout", self.repo_url, self.local_path]
        else:
            print(f"SVN更新: {self.local_path}")
            cmd = ["svn", "update", self.local_path]
        try:
            subprocess.run(cmd, check=True)
        except Exception as e:
            print(f"SVN操作失败: {e}")

    def detect_changes(self):
        """检测图库变更（简单实现：返回当前所有图片文件名）"""
        if not os.path.exists(self.local_path):
            return []
        files = []
        for fname in os.listdir(self.local_path):
            if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                files.append(fname)
        return files

    # 别名方法，保持向后兼容
    def sync(self):
        """sync() 是 update() 的别名"""
        return self.update()

    def get_images(self):
        """get_images() 是 detect_changes() 的别名"""
        return self.detect_changes()
