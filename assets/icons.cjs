// Run with Node.js and @resvg/resvg-js 2.6.2 to regenerate the checked-in icons.
const { Resvg } = require('@resvg/resvg-js')
const { readFileSync, writeFileSync } = require('node:fs')
const { join } = require('node:path')
const save = (name, data) => writeFileSync(join(__dirname, name), data)
const source = readFileSync(join(__dirname, 'nexus.svg'), 'utf8')
function png(width, mac = false) {
  const svg = mac ? source.replace('0 0 256 256', '-26 -26 308 308') : source
  return new Resvg(svg, {fitTo: {mode: 'width', value: width}}).render().asPng()
}
save('nexus.png', png(1024))
save('window.png', png(256))
save('sidebar.png', png(96))

const sizes = [16, 20, 24, 32, 40, 48, 64, 96, 128, 256]
const directory = Buffer.alloc(6 + sizes.length * 16)
directory.writeUInt16LE(1, 2)
directory.writeUInt16LE(sizes.length, 4)
let offset = directory.length
const images = sizes.map((size, index) => {
  const bytes = png(size)
  const i = 6 + index * 16
  directory[i] = directory[i+1] = size % 256
  directory.writeUInt16LE(1, i+4)
  directory.writeUInt16LE(32, i+6)
  directory.writeUInt32LE(bytes.length, i+8)
  directory.writeUInt32LE(offset, i+12)
  offset += bytes.length
  return bytes
})
save('nexus.ico', Buffer.concat([directory, ...images]))

function chunk(id, data) {
  const head = Buffer.alloc(8)
  head.write(id)
  head.writeUInt32BE(data.length + 8, 4)
  return Buffer.concat([head, data])
}
const types = {icp4:16, icp5:32, icp6:64, ic07:128, ic08:256, ic09:512,
               ic10:1024, ic11:32, ic12:64, ic13:256, ic14:512}
save('nexus.icns', chunk('icns', Buffer.concat(Object.entries(types)
  .map(([type, width]) => chunk(type, png(width, true))))))
