#!/bin/bash
echo "=====================begin========================"

# 根据项目实际情况调整
image="ocr_api"
port=10529
imageTag="dev"
dockerFile="Dockerfile"

# docker运行时的唯一名称，镜像名称_镜像tag，必须保证组合起来是唯一值
runName="${image}_${imageTag}"

echo "=====================开始构建======================="

# 打包镜像
docker build -f ${dockerFile} -t ${image}:${imageTag} .

# 删除并重新创建容器
docker stop ${runName} && docker rm ${runName}
docker run -d --restart=always \
    -v /etc/localtime:/etc/localtime \
    -v /mnt/data/paddlex_models:/root/.paddlex \
    -v /usr/share/fonts:/usr/share/fonts \
    --name=${runName} \
    -p ${port}:8000 \
    ${image}:${imageTag}

echo "=====================end========================="
